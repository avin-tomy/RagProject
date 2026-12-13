// In-memory access to the chunk text that indexing persists (the MongoDB
// `chunks` collection, see models/Chunk.js). It gives the agent two things vector search cannot:
//   - deterministic, reading-order page content (no similarity ranking), and
//   - BM25 keyword search for exact terms (codes, ratios, names, amounts) that
//     dense embeddings often miss.

const STOPWORDS = new Set([
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'have', 'how',
    'in', 'is', 'it', 'its', 'of', 'on', 'or', 'that', 'the', 'this', 'to', 'was', 'were',
    'what', 'when', 'where', 'which', 'who', 'why', 'will', 'with', 'does', 'do', 'did',
    'can', 'about', 'there', 'their', 'they', 'into', 'than', 'then', 'also', 'any', 'all',
]);

export function tokenize(text) {
    return String(text || '')
        .toLowerCase()
        .replace(/(\d),(?=\d)/g, '$1') // 1,541 -> 1541
        .match(/[a-z0-9]+(?:[.\-/][a-z0-9]+)*/g)
        ?.filter((t) => !STOPWORDS.has(t)) ?? [];
}

function chunkCoversPage(chunk, page) {
    const start = chunk.page;
    const end = chunk.pageEnd ?? chunk.page;
    return typeof start === 'number' && start <= page && page <= end;
}

/**
 * @param {() => Promise<Array<{ documentId: string, name: string, chunks: Array<{ text: string, page?: number, pageEnd?: number }> }>>} loadDocuments
 */
export function createChunkStore(loadDocuments) {
    let docsPromise = null;
    const bm25Cache = new Map();

    async function allChunks(documentIds) {
        if (!docsPromise) docsPromise = Promise.resolve(loadDocuments());
        const docs = await docsPromise;
        const allowed = Array.isArray(documentIds) ? new Set(documentIds.map(String)) : null;
        const out = [];
        for (const d of docs || []) {
            if (allowed && !allowed.has(String(d.documentId))) continue;
            (d.chunks || []).forEach((c, index) => {
                if (!c?.text) return;
                out.push({
                    documentId: String(d.documentId),
                    source: d.name,
                    index,
                    id: `${d.documentId}-${index}`,
                    text: c.text,
                    page: c.page,
                    pageEnd: c.pageEnd ?? undefined,
                });
            });
        }
        return out;
    }

    async function hasChunks(documentIds) {
        return (await allChunks(documentIds)).length > 0;
    }

    async function getPageChunks({ page, documentIds }) {
        const chunks = await allChunks(documentIds);
        return chunks.filter((c) => chunkCoversPage(c, page));
    }

    async function bm25Index(documentIds) {
        const key = Array.isArray(documentIds) ? [...documentIds].sort().join(',') : '*';
        if (bm25Cache.has(key)) return bm25Cache.get(key);

        const chunks = await allChunks(documentIds);
        const docTokens = chunks.map((c) => tokenize(c.text));
        const df = new Map();
        for (const tokens of docTokens) {
            for (const t of new Set(tokens)) df.set(t, (df.get(t) || 0) + 1);
        }
        const avgLen = docTokens.reduce((s, t) => s + t.length, 0) / (docTokens.length || 1);
        const tf = docTokens.map((tokens) => {
            const m = new Map();
            for (const t of tokens) m.set(t, (m.get(t) || 0) + 1);
            return m;
        });
        const index = { chunks, tf, lengths: docTokens.map((t) => t.length), df, avgLen, n: chunks.length };
        bm25Cache.set(key, index);
        return index;
    }

    async function keywordSearch({ query, k = 6, documentIds }) {
        const terms = [...new Set(tokenize(query))];
        if (terms.length === 0) return [];
        const { chunks, tf, lengths, df, avgLen, n } = await bm25Index(documentIds);
        const k1 = 1.2;
        const b = 0.75;
        const scored = [];
        for (let i = 0; i < chunks.length; i++) {
            let score = 0;
            let matched = 0;
            for (const t of terms) {
                const f = tf[i].get(t);
                if (!f) continue;
                matched++;
                const nt = df.get(t) || 0;
                const idf = Math.log(1 + (n - nt + 0.5) / (nt + 0.5));
                score += idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + (b * lengths[i]) / (avgLen || 1))));
            }
            if (score > 0) scored.push({ ...chunks[i], score, matchedTerms: matched });
        }
        // Require at least half of the query terms (or 1 for short queries) to
        // avoid flooding the context with chunks that share one common word.
        const minTerms = Math.max(1, Math.ceil(terms.length / 2));
        return scored
            .filter((c) => c.matchedTerms >= Math.min(minTerms, terms.length))
            .sort((a, b2) => b2.score - a.score)
            .slice(0, k);
    }

    return { getPageChunks, keywordSearch, hasChunks };
}

/**
 * Reciprocal-rank fusion of several ranked lists of items with an `id`.
 */
export function reciprocalRankFusion(lists, { k = 60, limit = 10 } = {}) {
    const scores = new Map();
    const items = new Map();
    for (const list of lists) {
        list.forEach((item, rank) => {
            scores.set(item.id, (scores.get(item.id) || 0) + 1 / (k + rank + 1));
            if (!items.has(item.id)) items.set(item.id, item);
        });
    }
    return [...scores.entries()]
        .sort((a, b) => b[1] - a[1])
        .slice(0, limit)
        .map(([id]) => items.get(id));
}
