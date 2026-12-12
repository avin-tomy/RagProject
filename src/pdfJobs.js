import fs from 'node:fs';
import { Pdf } from './models/Pdf.js';
import { Chunk, saveChunks, loadChunks } from './models/Chunk.js';
import { indexing } from './indexing.js';
import { buildKnowledgeGraph } from './graphBuilder.js';
import * as graph from './graph.js';
import { createPineconeClient, FAILED_UPLOAD_RETENTION_DAYS } from './config.js';
import { namespaceIndex, deleteDocumentVectors, fetchDocumentChunks } from './vectorIndex.js';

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
 *   queue: ReturnType<import('./jobQueue.js').createJobQueue>,
 *   sharedIndexName: string,
 *   onDocumentsChanged?: (userId: string) => void,
 * }} deps
 */
export function createPdfJobs({ queue, sharedIndexName, onDocumentsChanged = () => {} }) {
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
            await indexing({
                pdfPath: pdf.storedPath,
                indexName: sharedIndexName,
                namespace: pdf.indexName,
                buildGraph: false, // graphs are queued as their own job below
                documentId,
                documentName: pdf.originalName,
                onProgress: async (phase, pct) => {
                    if (phase === 'vectors') await update(pdf._id, { phase, progress: pct });
                },
                onChunks: async (chunks) => {
                    const n = await saveChunks({ userId: pdf.userId, pdfId: pdf._id, chunks });
                    await update(pdf._id, { chunkCount: n });
                },
                onTotalPages: async (totalPages) => {
                    await update(pdf._id, { pageCount: totalPages });
                },
            });
        } catch (err) {
            console.error('Indexing failed for', documentId, err.message);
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
        const wantsGraph = pdf.graphRequested && graph.getDriver();
        await update(pdf._id, {
            status: 'indexed',
            phase: wantsGraph ? 'graph-queued' : 'done',
            progress: 100,
        });
        onDocumentsChanged(String(pdf.userId));
        if (wantsGraph) enqueueGraph(pdf);
    }

    // ---- Knowledge graph ----------------------------------------------------
    async function runGraphJob(pdfId) {
        const pdf = await Pdf.findById(pdfId).lean();
        if (!pdf || pdf.status !== 'indexed') return;
        if (!graph.getDriver()) {
            await update(pdf._id, { phase: 'done', warning: 'Knowledge graph not built: Neo4j is not available.' });
            return;
        }

        let chunks = await loadChunks(pdf._id);
        if (chunks.length === 0) {
            // PDFs indexed by older versions: recover chunk text from the vectors.
            try {
                const ns = namespaceIndex(createPineconeClient(), sharedIndexName, pdf.indexName);
                chunks = await fetchDocumentChunks(ns, pdf._id.toString());
                if (chunks.length) {
                    const n = await saveChunks({ userId: pdf.userId, pdfId: pdf._id, chunks });
                    await update(pdf._id, { chunkCount: n });
                }
            } catch (err) {
                console.warn('Could not recover chunks from Pinecone:', err.message);
            }
        }
        if (chunks.length === 0) {
            await update(pdf._id, { phase: 'done', warning: 'Knowledge graph not built: no stored text for this PDF. Please upload it again.' });
            return;
        }

        await update(pdf._id, { status: 'indexing', phase: 'graph', progress: 0, warning: null });
        try {
            const result = await buildKnowledgeGraph({
                indexName: pdf.indexName,
                docName: pdf.docName || pdf._id.toString(),
                documentId: pdf._id.toString(),
                chunks,
                totalPages: pdf.pageCount || 0,
                onProgress: async (phase, pct) => {
                    if (phase === 'graph') await update(pdf._id, { progress: pct });
                },
            });
            const warning = result.failedBatches
                ? `Knowledge graph is incomplete: ${result.failedBatches} of ${result.totalBatches} extraction batches failed ` +
                  '(usually rate limits). Click "Build Graph" to retry.'
                : null;
            await update(pdf._id, { status: 'indexed', phase: 'done', progress: 100, graphEnabled: true, warning });
        } catch (err) {
            console.error('Graph build failed for', pdf._id.toString(), err.message);
            await update(pdf._id, {
                status: 'indexed', phase: 'done', progress: 100, graphEnabled: false,
                warning: `Knowledge graph not built: ${err.message}`,
            });
        }
        if (!(await Pdf.exists({ _id: pdf._id }))) {
            try { await graph.clearGraphDocument(pdf.indexName, pdf._id.toString()); } catch { /* ignore */ }
        }
    }

    // ---- Queue helpers --------------------------------------------------------
    function enqueueIndex(pdf) {
        return queue.enqueue({ id: `index:${pdf._id}`, userId: String(pdf.userId), type: 'index', run: () => runIndexJob(pdf._id) });
    }

    function enqueueGraph(pdf) {
        return queue.enqueue({ id: `graph:${pdf._id}`, userId: String(pdf.userId), type: 'graph', run: () => runGraphJob(pdf._id) });
    }

    function queuePosition(pdf) {
        return queue.position(`index:${pdf._id}`) || queue.position(`graph:${pdf._id}`);
    }

    // ---- Deletion -------------------------------------------------------------
    async function cleanupDocument(pdf) {
        const documentId = pdf._id.toString();
        await removeFile(pdf.storedPath);
        try {
            const ns = namespaceIndex(createPineconeClient(), sharedIndexName, pdf.indexName);
            await deleteDocumentVectors(ns, documentId);
        } catch (err) {
            console.warn(`Could not delete vectors of ${documentId}:`, err.message);
        }
        await Chunk.deleteMany({ pdfId: pdf._id });
        try { await graph.clearGraphDocument(pdf.indexName, documentId); } catch { /* ignore */ }
        onDocumentsChanged(String(pdf.userId));
    }

    // ---- Startup --------------------------------------------------------------

    /** Move chunk arrays embedded in Pdf documents into the Chunk collection. */
    async function migrateEmbeddedChunks() {
        let moved = 0;
        const cursor = Pdf.collection.find({ 'chunks.0': { $exists: true } }, { projection: { chunks: 1, userId: 1 } });
        for await (const doc of cursor) {
            let n = await Chunk.countDocuments({ pdfId: doc._id });
            if (n === 0) n = await saveChunks({ userId: doc.userId, pdfId: doc._id, chunks: doc.chunks });
            await Pdf.collection.updateOne({ _id: doc._id }, { $unset: { chunks: '' }, $set: { chunkCount: n } });
            moved++;
        }
        if (moved) console.log(`Moved chunks of ${moved} PDF(s) into the chunks collection.`);
    }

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
        if (requeued || lost) console.log(`Recovered jobs after restart: ${requeued} re-queued, ${lost} lost (file missing).`);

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
        migrateEmbeddedChunks,
        recoverJobs,
        fileExists,
    };
}
