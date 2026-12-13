// Helpers for per-user namespaces in the shared Pinecone index.
//
// Vector ids are "<documentId>-<chunkIndex>", so a document's vectors can be
// listed by id prefix. Deleting by id (rather than by metadata filter) works
// on every Pinecone index type.

const LIST_PAGE = 100;
const FETCH_BATCH = 100;
const DELETE_BATCH = 1000;

/** Pinecone index handle scoped to one user's namespace. */
export function namespaceIndex(pinecone, indexName, namespace) {
    if (!namespace) throw new Error('A namespace is required');
    return pinecone.Index(indexName).namespace(namespace);
}

/** All vector ids of one document, in chunk order. */
export async function listDocumentVectorIds(nsIndex, documentId) {
    const prefix = `${documentId}-`;
    const ids = [];
    let paginationToken;
    do {
        const page = await nsIndex.listPaginated({ prefix, limit: LIST_PAGE, paginationToken });
        for (const v of page.vectors || []) {
            if (v.id && /^\d+$/.test(v.id.slice(prefix.length))) ids.push(v.id);
        }
        paginationToken = page.pagination?.next;
    } while (paginationToken);
    return ids.sort((a, b) => Number(a.slice(prefix.length)) - Number(b.slice(prefix.length)));
}

/** Delete one document's vectors. Returns the number deleted. */
export async function deleteDocumentVectors(nsIndex, documentId) {
    let ids;
    try {
        ids = await listDocumentVectorIds(nsIndex, documentId);
    } catch (err) {
        // A namespace that does not exist yet has nothing to delete.
        if (/\b404\b|not found/i.test(err?.message || '')) return 0;
        throw err;
    }
    for (let i = 0; i < ids.length; i += DELETE_BATCH) {
        await nsIndex.deleteMany(ids.slice(i, i + DELETE_BATCH));
    }
    return ids.length;
}

/**
 * Recover a document's chunk text from its vectors' metadata (used when the
 * chunk text is not in MongoDB, e.g. for PDFs indexed by older versions).
 */
export async function fetchDocumentChunks(nsIndex, documentId) {
    const ids = await listDocumentVectorIds(nsIndex, documentId);
    const records = {};
    for (let i = 0; i < ids.length; i += FETCH_BATCH) {
        const fetched = await nsIndex.fetch(ids.slice(i, i + FETCH_BATCH));
        Object.assign(records, fetched.records || {});
    }
    return ids
        .map((id) => records[id])
        .filter((rec) => rec?.metadata?.text || rec?.metadata?.pageContent)
        .map((rec) => ({
            text: rec.metadata.text || rec.metadata.pageContent,
            page: rec.metadata.page,
            pageEnd: rec.metadata.pageEnd,
        }));
}
