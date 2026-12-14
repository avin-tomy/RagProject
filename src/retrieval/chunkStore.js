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
/**
 * Built once per store: every chunk (in document order), the chunks of each
 * document, and an inverted BM25 index (term -> chunks containing it) over all
 * of them. Searches restricted to some documents filter the postings, so a
 * different document selection never rebuilds anything.
 */
function buildIndex(docs) {
    const chunks = [];
    const byDocument = new Map();
    for (const d of docs || []) {
        const documentId = String(d.documentId);
        const own = byDocument.get(documentId) || [];
        byDocument.set(documentId, own);
        (d.chunks || []).forEach((c, index) => {
            if (!c?.text) return;
            const chunk = {
                documentId,
                source: d.name,
                index,
                id: `${d.documentId}-${index}`,
                text: c.text,
                page: c.page,
                pageEnd: c.pageEnd ?? undefined,
            };
            chunks.push(chunk);
            own.push(chunk);
        });
    }

    const lengths = new Array(chunks.length);
    const postings = new Map(); // term -> [chunk position, term frequency, ...]
    let totalLength = 0;
    chunks.forEach((c, i) => {
        const tokens = tokenize(c.text);
        lengths[i] = tokens.length;
        totalLength += tokens.length;
        const tf = new Map();
        for (const t of tokens) tf.set(t, (tf.get(t) || 0) + 1);
        for (const [t, f] of tf) {
            if (!postings.has(t)) postings.set(t, []);
            postings.get(t).push(i, f);
        }
    });
    return { chunks, byDocument, lengths, postings, avgLen: totalLength / (chunks.length || 1) };
}

/**
 * @param {() => Promise<Array<{ documentId: string, name: string, chunks: Array<{ text: string, page?: number, pageEnd?: number }> }>>} loadDocuments
 */
export function createChunkStore(loadDocuments) {
    let indexPromise = null;

    function index() {
        if (!indexPromise) {
            indexPromise = Promise.resolve().then(loadDocuments).then(buildIndex);
            indexPromise.catch(() => { indexPromise = null; }); // retry on the next call
        }
        return indexPromise;
    }

    /** Chunks of the given documents (all when not an array), in document order. */
    function select(idx, documentIds) {
        if (!Array.isArray(documentIds)) return idx.chunks;
        const allowed = new Set(documentIds.map(String));
        return idx.chunks.filter((c) => allowed.has(c.documentId));
    }

    async function hasChunks(documentIds) {
        const idx = await index();
        if (!Array.isArray(documentIds)) return idx.chunks.length > 0;
        return documentIds.some((id) => idx.byDocument.get(String(id))?.length);
    }

    async function getPageChunks({ page, documentIds }) {
        return select(await index(), documentIds).filter((c) => chunkCoversPage(c, page));
    }

    async function keywordSearch({ query, k = 6, documentIds }) {
        const terms = [...new Set(tokenize(query))];
        if (terms.length === 0) return [];
        const { chunks, lengths, postings, avgLen } = await index();
        const allowed = Array.isArray(documentIds) ? new Set(documentIds.map(String)) : null;
        const n = chunks.length;
        const k1 = 1.2;
        const b = 0.75;
        const scores = new Map(); // chunk position -> { score, matched }
        for (const t of terms) {
            const list = postings.get(t);
            if (!list) continue;
            const nt = list.length / 2;
            const idf = Math.log(1 + (n - nt + 0.5) / (nt + 0.5));
            for (let p = 0; p < list.length; p += 2) {
                const i = list[p];
                if (allowed && !allowed.has(chunks[i].documentId)) continue;
                const f = list[p + 1];
                const s = scores.get(i) || { score: 0, matched: 0 };
                s.score += idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + (b * lengths[i]) / (avgLen || 1))));
                s.matched++;
                scores.set(i, s);
            }
        }
        // Require at least half of the query terms (or 1 for short queries) to
        // avoid flooding the context with chunks that share one common word.
        const minTerms = Math.max(1, Math.ceil(terms.length / 2));
        return [...scores]
            .filter(([, s]) => s.score > 0 && s.matched >= minTerms)
            .sort((x, y) => y[1].score - x[1].score)
            .slice(0, k)
            .map(([i, s]) => ({ ...chunks[i], score: s.score, matchedTerms: s.matched }));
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
