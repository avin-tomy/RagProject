import fs from 'node:fs';
import { Pdf } from '../models/Pdf.js';
import { Chunk, saveChunks, loadChunks } from '../models/Chunk.js';
import { indexPdf } from '../ingestion/indexing.js';
import { buildKnowledgeGraph } from '../graph/graphBuilder.js';
import * as graph from '../graph/graph.js';
import { createPineconeClient, FAILED_UPLOAD_RETENTION_DAYS } from '../config.js';
import { namespaceIndex, deleteDocumentVectors } from '../retrieval/vectorIndex.js';
import { logger } from '../utils/logger.js';

const RESTART_LOST_FILE = 'Indexing was interrupted by a server restart and the uploaded file is no longer available. Please upload it again.';

function fileExists(p) {
    try { return Boolean(p) && fs.existsSync(p); } catch { return false; }
}

async function removeFile(p) {
    try { await fs.promises.unlink(p); } catch { /* ignore */ }
}

/**
 * Background work for uploaded PDFs: vector indexing and knowledge-graph
 * builds, run through the shared job queue, plus restart recovery.
 *
 * @param {{
 *   queue: ReturnType<import('./jobQueue.js').createJobQueue>,       vector indexing
 *   graphQueue?: ReturnType<import('./jobQueue.js').createJobQueue>, graph builds (default: `queue`)
 *   sharedIndexName: string,
 *   onDocumentsChanged?: (userId: string) => void,
 * }} deps
 */
export function createPdfJobs({ queue, graphQueue = queue, sharedIndexName, onDocumentsChanged = () => {} }) {
    const update = (id, fields) => Pdf.updateOne({ _id: id }, { $set: fields });

    // ---- Vector indexing ----------------------------------------------------
    async function runIndexJob(pdfId) {
        const pdf = await Pdf.findById(pdfId).lean();
        if (!pdf || pdf.status === 'indexed') return;
        if (!fileExists(pdf.storedPath)) {
            await update(pdf._id, { status: 'failed', error: RESTART_LOST_FILE });
            return;
        }

        await update(pdf._id, { status: 'indexing', phase: 'vectors', progress: 0, error: null, warning: null });
        const documentId = pdf._id.toString();
        try {
            const { chunks, totalPages } = await indexPdf({
                pdfPath: pdf.storedPath,
                indexName: sharedIndexName,
                namespace: pdf.tenantKey,
                documentId,
                documentName: pdf.originalName,
                onProgress: (pct) => update(pdf._id, { progress: pct }),
            });
            // Chunk text is kept for keyword search, page reads and graph builds.
            const n = await saveChunks({ userId: pdf.userId, pdfId: pdf._id, chunks });
            await update(pdf._id, { chunkCount: n, pageCount: totalPages });
        } catch (err) {
            logger.error('Indexing failed for', documentId, err.message);
            // Keep the file so the user can retry without uploading again.
            await update(pdf._id, { status: 'failed', phase: '', error: err.message });
            return;
        }

        // The PDF may have been deleted while it was being indexed.
        if (!(await Pdf.exists({ _id: pdf._id }))) {
            await cleanupDocument({ ...pdf, _id: pdf._id });
            return;
        }

        await removeFile(pdf.storedPath);
        // Queue the graph even if Neo4j is briefly unreachable: the graph job
        // waits and retries instead of silently skipping it.
        const wantsGraph = pdf.graphRequested && graph.isGraphConfigured();
        await update(pdf._id, {
            status: 'indexed',
            phase: wantsGraph ? 'graph-queued' : 'done',
            progress: 100,
        });
        onDocumentsChanged(String(pdf.userId));
        if (wantsGraph) enqueueGraph(pdf);
    }

    // ---- Knowledge graph ----------------------------------------------------
    // Retry schedule while Neo4j is unreachable: 1, 2, 5, 10 minutes, then
    // every 15 minutes for about 12 hours in total.
    const RETRY_DELAYS_MIN = [1, 2, 5, 10, ...Array(46).fill(15)];
    const graphRetries = new Map(); // pdfId -> attempts so far

    async function waitForGraphDatabase(pdf) {
        const id = String(pdf._id);
        const attempt = graphRetries.get(id) || 0;
        if (attempt >= RETRY_DELAYS_MIN.length) {
            graphRetries.delete(id);
            await update(pdf._id, {
                status: 'indexed', phase: 'done', graphEnabled: false,
                warning: 'Knowledge graph not built: the graph database (Neo4j) was unreachable for several hours. Click "Build Graph" to try again.',
            });
            return;
        }
        graphRetries.set(id, attempt + 1);
        const delay = RETRY_DELAYS_MIN[attempt];
        await update(pdf._id, {
            status: 'indexed', phase: 'graph-queued',
            warning: `Waiting for the graph database (Neo4j) to become reachable; retrying automatically in ${delay} min. The PDF is already searchable.`,
        });
        const timer = setTimeout(() => enqueueGraph(pdf), delay * 60 * 1000);
        timer.unref?.();
    }

    async function runGraphJob(pdfId) {
        const pdf = await Pdf.findById(pdfId).lean();
        if (!pdf || pdf.status !== 'indexed') return;
        if (!graph.isGraphConfigured()) {
            await update(pdf._id, { phase: 'done', warning: 'Knowledge graph not built: Neo4j is not configured on the server.' });
            return;
        }
        if (!(await graph.ensureGraphConnected({ force: true }))) {
            await waitForGraphDatabase(pdf);
            return;
        }

        const chunks = await loadChunks(pdf._id);
        if (chunks.length === 0) {
            await update(pdf._id, { phase: 'done', warning: 'Knowledge graph not built: no stored text for this PDF. Please upload it again.' });
            return;
        }

        await update(pdf._id, { status: 'indexing', phase: 'graph', progress: 0, warning: null });
        try {
            const result = await buildKnowledgeGraph({
                tenantKey: pdf.tenantKey,
                documentId: pdf._id.toString(),
                chunks,
                totalPages: pdf.pageCount || 0,
                onProgress: (pct) => update(pdf._id, { progress: pct }),
            });
            const warning = result.failedPassages
                ? `Knowledge graph is incomplete: ${result.failedPassages} of ${result.totalPassages} passages could not be extracted ` +
                  '(model errors or rate limits). Click "Build Graph" to retry.'
                : null;
            graphRetries.delete(String(pdf._id));
            await update(pdf._id, { status: 'indexed', phase: 'done', progress: 100, graphEnabled: true, warning });
        } catch (err) {
            if (graph.isGraphUnavailableError(err)) {
                // Lost the database mid-build: reconnect and rebuild later.
                logger.warn('Graph database unreachable during build of', pdf._id.toString(), '- will retry');
                await graph.markGraphUnavailable();
                await waitForGraphDatabase(pdf);
                return;
            }
            logger.error('Graph build failed for', pdf._id.toString(), err.message);
            // The builder only replaces a graph after extraction succeeded, so
            // a failed rebuild leaves the previous graph usable.
            const hadGraph = Boolean(pdf.graphEnabled);
            await update(pdf._id, {
                status: 'indexed', phase: 'done', progress: 100, graphEnabled: hadGraph,
                warning: hadGraph
                    ? `Knowledge graph rebuild failed (${err.message}); the previous graph is still used. Click "Build Graph" to try again.`
                    : `Knowledge graph not built: ${err.message}. Click "Build Graph" to try again.`,
            });
        }
        if (!(await Pdf.exists({ _id: pdf._id }))) {
            try { await graph.clearGraphDocument(pdf.tenantKey, pdf._id.toString()); } catch { /* ignore */ }
        }
    }

    // ---- Queue helpers --------------------------------------------------------
    function enqueueIndex(pdf) {
        return queue.enqueue({ id: `index:${pdf._id}`, userId: String(pdf.userId), type: 'index', run: () => runIndexJob(pdf._id) });
    }

    function enqueueGraph(pdf) {
        return graphQueue.enqueue({ id: `graph:${pdf._id}`, userId: String(pdf.userId), type: 'graph', run: () => runGraphJob(pdf._id) });
    }

    function queuePosition(pdf) {
        return queue.position(`index:${pdf._id}`) || graphQueue.position(`graph:${pdf._id}`);
    }

    // ---- Deletion -------------------------------------------------------------
    async function cleanupDocument(pdf) {
        const documentId = pdf._id.toString();
        await removeFile(pdf.storedPath);
        try {
            const ns = namespaceIndex(createPineconeClient(), sharedIndexName, pdf.tenantKey);
            await deleteDocumentVectors(ns, documentId);
        } catch (err) {
            logger.warn(`Could not delete vectors of ${documentId}:`, err.message);
        }
        await Chunk.deleteMany({ pdfId: pdf._id });
        try { await graph.clearGraphDocument(pdf.tenantKey, documentId); } catch (err) {
            logger.warn(`Could not delete graph data of ${documentId}:`, err.message);
        }
        onDocumentsChanged(String(pdf.userId));
    }

    // ---- Startup --------------------------------------------------------------

    /** Re-enqueue work that was pending when the server stopped. */
    async function recoverJobs() {
        const pending = await Pdf.find({
            $or: [
                { status: { $in: ['uploading', 'queued'] } },
                { status: 'indexing' },
                { status: 'indexed', phase: 'graph-queued' },
            ],
        }).sort({ createdAt: 1 }).lean();

        let requeued = 0;
        let lost = 0;
        for (const pdf of pending) {
            const graphStage = pdf.status === 'indexed' || (pdf.status === 'indexing' && pdf.phase === 'graph');
            if (graphStage) {
                await update(pdf._id, { status: 'indexed', phase: 'graph-queued' });
                enqueueGraph(pdf);
                requeued++;
            } else if (fileExists(pdf.storedPath)) {
                await update(pdf._id, { status: 'queued', phase: '', progress: 0 });
                enqueueIndex(pdf);
                requeued++;
            } else {
                await update(pdf._id, { status: 'failed', error: RESTART_LOST_FILE });
                lost++;
            }
        }
        if (requeued || lost) logger.info(`Recovered jobs after restart: ${requeued} re-queued, ${lost} lost (file missing).`);

        // Failed uploads keep their file for "Retry" for a limited time.
        const cutoff = new Date(Date.now() - FAILED_UPLOAD_RETENTION_DAYS * 24 * 3600 * 1000);
        const stale = await Pdf.find({ status: 'failed', updatedAt: { $lt: cutoff } }).select('storedPath').lean();
        for (const p of stale) await removeFile(p.storedPath);
    }

    return {
        enqueueIndex,
        enqueueGraph,
        queuePosition,
        cleanupDocument,
        recoverJobs,
        fileExists,
    };
}
