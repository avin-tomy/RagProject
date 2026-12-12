import mongoose from 'mongoose';

// One document per chunk. Chunk text used to live in an array inside the Pdf
// document, which hits MongoDB's 16 MB document limit for large PDFs and made
// every Pdf query heavy.
const chunkSchema = new mongoose.Schema({
    userId: { type: mongoose.Schema.Types.ObjectId, ref: 'User', required: true },
    pdfId: { type: mongoose.Schema.Types.ObjectId, ref: 'Pdf', required: true },
    index: { type: Number, required: true },
    text: { type: String, required: true },
    page: { type: Number },
    pageEnd: { type: Number },
}, { versionKey: false });

chunkSchema.index({ pdfId: 1, index: 1 }, { unique: true });
chunkSchema.index({ userId: 1 });

export const Chunk = mongoose.model('Chunk', chunkSchema);

const INSERT_BATCH = 500;

/** Replace all chunks of a PDF. */
export async function saveChunks({ userId, pdfId, chunks }) {
    await Chunk.deleteMany({ pdfId });
    const rows = (chunks || []).map((c, index) => ({
        userId,
        pdfId,
        index,
        text: c.text,
        page: c.page,
        pageEnd: c.pageEnd ?? undefined,
    })).filter((r) => r.text);
    for (let i = 0; i < rows.length; i += INSERT_BATCH) {
        await Chunk.insertMany(rows.slice(i, i + INSERT_BATCH), { ordered: false });
    }
    return rows.length;
}

/** Chunks of one PDF in reading order. */
export async function loadChunks(pdfId) {
    const rows = await Chunk.find({ pdfId }).sort({ index: 1 }).select('text page pageEnd -_id').lean();
    return rows.map((r) => ({ text: r.text, page: r.page, pageEnd: r.pageEnd ?? undefined }));
}

/** Chunks of several PDFs, grouped by PDF id, each in reading order. */
export async function loadChunksForPdfs(pdfIds) {
    const byPdf = new Map(pdfIds.map((id) => [String(id), []]));
    const cursor = Chunk.find({ pdfId: { $in: pdfIds } })
        .sort({ pdfId: 1, index: 1 })
        .select('pdfId text page pageEnd -_id')
        .lean()
        .cursor();
    for await (const r of cursor) {
        byPdf.get(String(r.pdfId))?.push({ text: r.text, page: r.page, pageEnd: r.pageEnd ?? undefined });
    }
    return byPdf;
}
