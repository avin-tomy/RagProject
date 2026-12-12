import { createChunkStore } from './chunkStore.js';

/**
 * Per-user cache of chunk stores (chunk text + BM25 index).
 *
 * Previously every question reloaded all of the user's chunk text from
 * MongoDB and rebuilt the keyword index (tens of MB per question for users
 * with many PDFs). Now the store is built once and reused until the user's
 * set of indexed documents changes.
 *
 * - The cache key is the user; the entry is valid while the "signature"
 *   (document ids, chunk counts and display names) is unchanged.
 * - Least-recently-used entries are evicted beyond `maxUsers` or `maxBytes`,
 *   and entries expire after `ttlMs` of inactivity.
 * - Concurrent requests for the same user share one load.
 *
 * @param {{
 *   loadDocuments: (documents: Array<{documentId: string, name: string}>) =>
 *     Promise<Array<{ documentId: string, name: string, chunks: Array<{text: string}> }>>,
 *   maxUsers?: number, maxBytes?: number, ttlMs?: number, now?: () => number,
 * }} options
 */
export function createChunkCache({
    loadDocuments,
    maxUsers = 50,
    maxBytes = 200 * 1024 * 1024,
    ttlMs = 15 * 60 * 1000,
    now = () => Date.now(),
} = {}) {
    const entries = new Map(); // userId -> { signature, promise, bytes, lastUsed }

    function signatureOf(documents) {
        return documents
            .map((d) => `${d.documentId}:${d.chunkCount ?? ''}:${d.name}`)
            .sort()
            .join('|');
    }

    function totalBytes() {
        let sum = 0;
        for (const e of entries.values()) sum += e.bytes || 0;
        return sum;
    }

    function evict() {
        const t = now();
        for (const [k, e] of entries) {
            if (t - e.lastUsed > ttlMs) entries.delete(k);
        }
        const byAge = () => [...entries.entries()].sort((a, b) => a[1].lastUsed - b[1].lastUsed);
        while (entries.size > maxUsers) entries.delete(byAge()[0][0]);
        while (entries.size > 1 && totalBytes() > maxBytes) entries.delete(byAge()[0][0]);
    }

    /**
     * @param {string} userId
     * @param {Array<{documentId: string, name: string, chunkCount?: number}>} documents all of the user's queryable documents
     */
    async function get(userId, documents) {
        const key = String(userId);
        const signature = signatureOf(documents);
        const existing = entries.get(key);
        if (existing && existing.signature === signature && now() - existing.lastUsed <= ttlMs) {
            existing.lastUsed = now();
            return existing.promise;
        }

        const entry = { signature, lastUsed: now(), bytes: 0 };
        entry.promise = (async () => {
            const docs = await loadDocuments(documents);
            entry.bytes = docs.reduce((s, d) => s + (d.chunks || []).reduce((a, c) => a + (c.text?.length || 0) * 2, 0), 0);
            evict();
            return createChunkStore(async () => docs);
        })();
        entries.set(key, entry);
        try {
            return await entry.promise;
        } catch (err) {
            if (entries.get(key) === entry) entries.delete(key);
            throw err;
        }
    }

    function invalidate(userId) {
        entries.delete(String(userId));
    }

    function stats() {
        return { users: entries.size, bytes: totalBytes() };
    }

    return { get, invalidate, stats };
}
