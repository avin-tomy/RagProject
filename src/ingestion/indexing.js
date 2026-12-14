import { PineconeStore } from '@langchain/pinecone';
import {
    createEmbeddingModel,
    createPineconeClient,
    getPineconeCloud,
    getPineconeRegion,
    assertIndexCompatible,
    isNotFoundError,
    EMBEDDING_DIMENSION,
    INDEX_METRIC,
} from '../config.js';
import { chunkPages, cleanPageText, isTableOfContents, removeRepeatedLines } from './chunking.js';
import { loadPdfPages } from './pdfLoader.js';
import { deleteDocumentVectors } from '../retrieval/vectorIndex.js';
import { withRetry, validateRetryOptions, DEFAULT_MAX_ATTEMPTS, DEFAULT_RETRY_BASE_DELAY_MS } from '../utils/retry.js';
import { logger } from '../utils/logger.js';

// Smaller batches isolate failures and show progress on large documents.
export const INDEX_BATCH_SIZE = 50;
// Batches embedded / written at once (they used to run one after another).
export const INDEX_BATCH_CONCURRENCY = 4;

const RETRY = { maxAttempts: DEFAULT_MAX_ATTEMPTS, baseDelayMs: DEFAULT_RETRY_BASE_DELAY_MS };

/** Run `fn` over `items` with at most `limit` in flight; results keep input order. */
async function mapConcurrent(items, limit, fn) {
    const results = new Array(items.length);
    let next = 0;
    const worker = async () => {
        while (next < items.length) {
            const i = next++;
            results[i] = await fn(items[i], i);
        }
    };
    await Promise.all(Array.from({ length: Math.min(limit, items.length) }, worker));
    return results;
}

/**
 * Make sure the shared Pinecone index exists with the right dimension and
 * metric, creating it on first use. An existing incompatible index is an
 * error, never deleted: it holds every user's vectors.
 */
export async function ensurePineconeIndex(pinecone, indexName) {
    let existing;
    try {
        existing = await pinecone.describeIndex(indexName);
    } catch (err) {
        if (!isNotFoundError(err)) throw err;
    }
    if (existing) {
        assertIndexCompatible(existing, indexName);
        return existing;
    }

    const cloud = getPineconeCloud();
    const region = getPineconeRegion();
    logger.info(`Creating Pinecone index "${indexName}" (dimension=${EMBEDDING_DIMENSION}, metric=${INDEX_METRIC}, ${cloud}/${region})...`);
    try {
        await pinecone.createIndex({
            name: indexName,
            dimension: EMBEDDING_DIMENSION,
            metric: INDEX_METRIC,
            spec: { serverless: { cloud, region } },
            waitUntilReady: true,
        });
    } catch (err) {
        // Another upload created it at the same moment.
        if (!(err?.status === 409 || /ALREADY_EXISTS/i.test(err?.message || ''))) throw err;
    }
    const created = await pinecone.describeIndex(indexName);
    assertIndexCompatible(created, indexName);
    return created;
}

export function partitionIntoBatches(chunkedDocs, chunkIds, batchSize) {
    if (!Number.isInteger(batchSize) || batchSize < 1) {
        throw new Error('batchSize must be a positive integer');
    }
    if (chunkIds.length !== chunkedDocs.length) {
        throw new Error('chunkIds and chunkedDocs must have the same length');
    }
    const batches = [];
    for (let start = 0; start < chunkedDocs.length; start += batchSize) {
        const docs = chunkedDocs.slice(start, start + batchSize);
        batches.push({
            number: batches.length + 1,
            start,
            end: start + docs.length - 1,
            docs,
            ids: chunkIds.slice(start, start + batchSize),
        });
    }
    return batches;
}

function describeBatch(batch, totalBatches) {
    return `Batch ${batch.number}/${totalBatches} (chunks ${batch.start}-${batch.end})`;
}

/** Clean pages, drop table-of-contents pages, and chunk the rest. */
export async function buildChunks(rawPages, options = {}) {
    const pages = [];
    let tocPagesSkipped = 0;
    for (const { page, text } of removeRepeatedLines(rawPages)) {
        const cleaned = cleanPageText(text);
        if (!cleaned) continue;
        if (isTableOfContents(cleaned)) {
            tocPagesSkipped++;
            continue;
        }
        pages.push({ page, text: cleaned });
    }
    const docs = await chunkPages(pages, options);
    return { docs, tocPagesSkipped };
}

export async function embedBatches(chunkedDocs, chunkIds, embeddingModel, batchSize = INDEX_BATCH_SIZE, options = {}) {
    const {
        maxAttempts = RETRY.maxAttempts,
        baseDelayMs = RETRY.baseDelayMs,
        concurrency = INDEX_BATCH_CONCURRENCY,
        // Text actually embedded for a chunk (e.g. with a document-name prefix).
        // The stored pageContent is unchanged.
        textForEmbedding = (doc) => doc.pageContent || '',
    } = options;

    validateRetryOptions({ maxAttempts, baseDelayMs });
    const batches = partitionIntoBatches(chunkedDocs, chunkIds, batchSize);

    const outcomes = await mapConcurrent(batches, concurrency, async (batch) => {
        const label = describeBatch(batch, batches.length);
        const texts = batch.docs.map((doc) => String(textForEmbedding(doc) ?? '').trim() || '[empty]');
        const result = await withRetry(
            () => embeddingModel.embedDocuments(texts),
            { label: `${label} embedding`, maxAttempts, baseDelayMs }
        );
        if (!result.ok) {
            return { failure: { label, message: result.message, attempts: result.attempts } };
        }
        if (!Array.isArray(result.value) || result.value.length !== batch.docs.length) {
            return { failure: { label, message: `Expected ${batch.docs.length} embeddings, got ${result.value?.length ?? 0}`, attempts: result.attempts } };
        }
        if (result.value.some((v) => !Array.isArray(v) || v.length === 0)) {
            return { failure: { label, message: 'One or more embeddings came back empty', attempts: result.attempts } };
        }
        logger.debug(`  ${label}: embedded`);
        return { batch: { ...batch, vectors: result.value } };
    });

    const prepared = outcomes.filter((o) => o.batch).map((o) => o.batch);
    const failures = outcomes.filter((o) => o.failure).map((o) => o.failure);
    const embedded = prepared.reduce((sum, b) => sum + b.docs.length, 0);
    return { total: chunkedDocs.length, embedded, batches: batches.length, prepared, failures };
}

export async function upsertBatches(preparedBatches, vectorStore, options = {}) {
    const { maxAttempts = RETRY.maxAttempts, baseDelayMs = RETRY.baseDelayMs, concurrency = INDEX_BATCH_CONCURRENCY } = options;
    validateRetryOptions({ maxAttempts, baseDelayMs });

    const total = preparedBatches.reduce((sum, batch) => sum + batch.docs.length, 0);
    const results = await mapConcurrent(preparedBatches, concurrency, async (batch) => {
        const label = describeBatch(batch, preparedBatches.length);
        const result = await withRetry(
            () => vectorStore.addVectors(batch.vectors, batch.docs, { ids: batch.ids }),
            { label: `${label} upsert`, maxAttempts, baseDelayMs }
        );
        return { batch, label, result };
    });
    const failures = results.filter((r) => !r.result.ok)
        .map((r) => ({ label: r.label, message: r.result.message, attempts: r.result.attempts }));
    const succeeded = results.filter((r) => r.result.ok).reduce((sum, r) => sum + r.batch.docs.length, 0);
    return { total, succeeded, failures };
}

function summarizeFailures(failures) {
    return failures.map((f) => `${f.label}: ${f.message}`).join('; ');
}

/**
 * Index one uploaded PDF into the user's namespace of the shared index.
 *
 * Embeddings are computed before anything is written, so a failure leaves a
 * previous version of the document (re-index case) intact. Vector ids are
 * "<documentId>-<chunkIndex>", which makes re-indexing idempotent.
 *
 * @param {{
 *   pdfPath: string,
 *   indexName: string,       shared Pinecone index
 *   namespace: string,       the user's tenant key
 *   documentId: string,
 *   documentName: string,    user-facing file name (for embeddings and citations)
 *   onProgress?: (pct: number) => Promise<void> | void,
 * }} options
 * @returns {Promise<{ chunks: Array<{ text: string, page: number, pageEnd?: number }>, totalPages: number }>}
 */
export async function indexPdf({ pdfPath, indexName, namespace, documentId, documentName, onProgress = () => {} }) {
    if (!indexName || !namespace || !documentId) {
        throw new Error('indexPdf requires indexName, namespace and documentId');
    }

    const { pages: rawPages, totalPages } = await loadPdfPages(pdfPath);
    const { docs, tocPagesSkipped } = await buildChunks(rawPages, {
        metadata: { source: documentName, documentId },
    });
    logger.info(`Indexing "${documentName}": ${totalPages} pages, ${docs.length} chunks` +
        (tocPagesSkipped ? ` (skipped ${tocPagesSkipped} table-of-contents pages)` : ''));

    if (docs.length === 0) {
        const textChars = rawPages.reduce((sum, p) => sum + (p.text || '').trim().length, 0);
        throw new Error(textChars === 0
            ? 'This PDF has no extractable text (it is probably scanned or image-only). ' +
              'Run OCR on it (for example, "Save as searchable PDF" in Acrobat or ocrmypdf) and upload it again.'
            : 'No chunks were generated from the PDF.');
    }

    const chunkIds = docs.map((_, i) => `${documentId}-${i}`);
    const embeddingModel = createEmbeddingModel();
    const pinecone = createPineconeClient();
    await ensurePineconeIndex(pinecone, indexName);
    const baseIndex = pinecone.Index(indexName);
    const vectorStore = await PineconeStore.fromExistingIndex(embeddingModel, {
        pineconeIndex: baseIndex,
        namespace,
        maxConcurrency: 5,
    });

    // Give every chunk its document context so retrieval can tell documents
    // apart and short chunks keep their meaning.
    const title = String(documentName || '').replace(/\.pdf$/i, '');
    const embedded = await embedBatches(docs, chunkIds, embeddingModel, INDEX_BATCH_SIZE, {
        ...RETRY,
        textForEmbedding: (doc) => `Document: ${title}\n\n${doc.pageContent || ''}`,
    });
    if (embedded.failures.length) throw new Error(`Embedding failed: ${summarizeFailures(embedded.failures)}`);
    await onProgress(40);

    // Remove stale vectors of this document (re-index case) without touching
    // other documents.
    try {
        await deleteDocumentVectors(baseIndex.namespace(namespace), documentId);
    } catch (err) {
        throw new Error(`Could not remove stale vectors: ${err.message}`);
    }

    const upserted = await upsertBatches(embedded.prepared, vectorStore, RETRY);
    if (upserted.failures.length) throw new Error(`Upsert failed: ${summarizeFailures(upserted.failures)}`);
    await onProgress(100);

    return {
        chunks: docs.map((doc) => ({ text: doc.pageContent, page: doc.metadata?.page, pageEnd: doc.metadata?.pageEnd })),
        totalPages,
    };
}
