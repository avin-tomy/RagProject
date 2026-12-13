import mongoose from 'mongoose';

const pdfSchema = new mongoose.Schema({
    userId: { type: mongoose.Schema.Types.ObjectId, ref: 'User', required: true, index: true },
    originalName: { type: String, required: true },
    storedPath: { type: String, required: true },
    docName: { type: String },
    size: { type: Number, required: true },
    // queued   -> waiting in the indexing queue
    // indexing -> vectors being built, or (phase "graph") graph being built
    // indexed  -> searchable (phase "graph-queued" while a graph build waits)
    // failed   -> indexing failed; the file is kept for a while so it can be retried
    status: { type: String, enum: ['uploading', 'queued', 'indexing', 'indexed', 'failed'], default: 'uploading' },
    phase: { type: String, default: '' },
    progress: { type: Number, default: 0 },
    error: { type: String },
    // Non-fatal problem, e.g. an incomplete knowledge graph.
    warning: { type: String },
    graphEnabled: { type: Boolean, default: false },
    // Whether a knowledge graph was requested for this upload.
    graphRequested: { type: Boolean, default: false },
    // Chunk text lives in the Chunk collection; this is just the count.
    chunkCount: { type: Number, default: 0 },
    // Per-user key: Pinecone namespace in the shared index and Neo4j indexName.
    indexName: { type: String, required: true },
    uploadedAt: { type: Date, default: Date.now },
    pageCount: { type: Number, default: 0 },
}, { timestamps: true });

pdfSchema.index({ userId: 1, status: 1 });

export const Pdf = mongoose.model('Pdf', pdfSchema);

/**
 * Knowledge-graph status of a PDF record, for the UI and the agent:
 * building | queued | ready | incomplete | failed | none.
 */
export function graphState(p) {
    if (p.phase === 'graph') return 'building';
    if (p.phase === 'graph-queued') return 'queued';
    if (p.graphEnabled) return p.warning ? 'incomplete' : 'ready';
    return p.graphRequested && p.warning ? 'failed' : 'none';
}
