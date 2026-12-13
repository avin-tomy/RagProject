import express from 'express';
import multer from 'multer';
import mongoose from 'mongoose';
import fs from 'node:fs';
import { User } from '../models/User.js';
import { Pdf, graphState } from '../models/Pdf.js';
import { authMiddleware } from '../middleware/auth.js';
import { withDisplayNames } from '../utils/displayNames.js';
import { MAX_PDFS_PER_USER, MAX_PENDING_PER_USER } from '../config.js';
import * as graph from '../graph/graph.js';
import { logger } from '../utils/logger.js';

export const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const PENDING_STATUSES = ['uploading', 'queued', 'indexing'];

function formatSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / 1024 / 1024).toFixed(2) + ' MB';
}

/**
 * /api/pdfs: upload (queued for indexing), list, retry, build graph, delete.
 *
 * @param {{ jobs: ReturnType<import('../jobs/pdfJobs.js').createPdfJobs>, uploadsDir: string }} deps
 */
export function createPdfRouter({ jobs, uploadsDir }) {
    const router = express.Router();

    // Malformed ids are "not found", not a database error.
    router.param('id', (req, res, next, id) => (
        mongoose.isValidObjectId(id) ? next() : res.status(404).json({ error: 'Not found' })
    ));

    const upload = multer({
        storage: multer.diskStorage({
            destination: (_req, _file, cb) => cb(null, uploadsDir),
            filename: (_req, file, cb) => cb(null, `${Date.now()}-${Math.random().toString(36).slice(2, 8)}-${file.originalname.replace(/[^a-zA-Z0-9._-]/g, '_')}`),
        }),
        limits: { fileSize: MAX_UPLOAD_BYTES, files: 1 },
        fileFilter: (_req, file, cb) => {
            if (file.mimetype === 'application/pdf' || file.originalname.toLowerCase().endsWith('.pdf')) cb(null, true);
            else cb(Object.assign(new Error('Only PDF files are allowed'), { status: 400 }));
        },
    });

    // Multer errors (too large, wrong type) as JSON 400s instead of HTML 500s.
    function uploadSingle(req, res, next) {
        upload.single('file')(req, res, (err) => {
            if (!err) return next();
            const message = err.code === 'LIMIT_FILE_SIZE'
                ? `File too large. Maximum size is ${MAX_UPLOAD_BYTES / 1024 / 1024} MB.`
                : err.message || 'Upload failed';
            return res.status(err.status || 400).json({ error: message });
        });
    }

    async function uploadLimitError(userId) {
        const [total, pending] = await Promise.all([
            Pdf.countDocuments({ userId }),
            Pdf.countDocuments({ userId, status: { $in: PENDING_STATUSES } }),
        ]);
        if (total >= MAX_PDFS_PER_USER) {
            return `You have reached the limit of ${MAX_PDFS_PER_USER} PDFs. Remove some PDFs before uploading more.`;
        }
        if (pending >= MAX_PENDING_PER_USER) {
            return `You already have ${pending} PDFs waiting to be indexed. Please wait for them to finish before uploading more.`;
        }
        return null;
    }

    // Reject before receiving the file body when the user is already at a limit.
    async function checkUploadLimits(req, res, next) {
        try {
            const error = await uploadLimitError(req.user.id);
            if (error) return res.status(429).json({ error });
            next();
        } catch (err) {
            logger.error(`${req.method} ${req.originalUrl} failed:`, err);
            res.status(500).json({ error: 'Request failed. Please try again.' });
        }
    }

    // Never wait for Neo4j here: the dashboard polls this endpoint. If it is
    // not connected, start a (rate-limited) reconnect in the background.
    function graphStatus() {
        const configured = graph.isGraphConfigured();
        const connected = configured && Boolean(graph.getDriver());
        if (configured && !connected) graph.ensureGraphConnected();
        return { configured, connected };
    }

    function serializePdf(p) {
        const queued = p.status === 'queued' || p.phase === 'graph-queued';
        return {
            id: p._id,
            name: p.displayName || p.originalName,
            size: formatSize(p.size),
            status: p.status,
            phase: p.phase || '',
            progress: p.progress || 0,
            graphEnabled: p.graphEnabled || false,
            graphQueued: p.phase === 'graph-queued',
            graphState: graphState(p),
            queuePosition: queued ? jobs.queuePosition(p) : 0,
            error: p.error,
            warning: p.warning,
            canRetry: p.status === 'failed' && jobs.fileExists(p.storedPath),
            uploadedAt: p.createdAt ? new Date(p.createdAt).toLocaleString() : '',
        };
    }

    router.post('/', authMiddleware, checkUploadLimits, uploadSingle, async (req, res) => {
        const removeUpload = () => req.file && fs.promises.unlink(req.file.path).catch(() => {});
        try {
            if (!req.file) return res.status(400).json({ error: 'No file uploaded' });
            const user = await User.findById(req.user.id);
            if (!user) {
                await removeUpload();
                return res.status(404).json({ error: 'User not found' });
            }
            // Re-check: several uploads may have been in flight at once.
            const limitError = await uploadLimitError(user._id);
            if (limitError) {
                await removeUpload();
                return res.status(429).json({ error: limitError });
            }

            // Opt-in per upload (the UI checkbox); "Build Graph" can add one later.
            const buildGraph = req.body?.buildGraph === 'true' || req.body?.buildGraph === true;
            const pdf = await Pdf.create({
                userId: user._id,
                originalName: req.file.originalname,
                storedPath: req.file.path,
                size: req.file.size,
                status: 'queued',
                graphRequested: buildGraph && graph.isGraphConfigured(),
                graphEnabled: false,
                tenantKey: user.tenantKey,
                ...(buildGraph && !graph.isGraphConfigured()
                    ? { warning: 'Knowledge graph not built: Neo4j is not configured on the server.' }
                    : {}),
            });

            jobs.enqueueIndex(pdf);
            res.json({ pdf: serializePdf(pdf.toObject()) });
        } catch (err) {
            await removeUpload();
            logger.error('Upload error:', err);
            res.status(500).json({ error: 'Upload failed. Please try again.' });
        }
    });

    router.get('/', authMiddleware, async (req, res) => {
        try {
            // Metadata only: the dashboard polls this while anything is indexing.
            const pdfs = await Pdf.find({ userId: req.user.id }).sort({ createdAt: -1 }).lean();
            res.json({ pdfs: withDisplayNames(pdfs).map(serializePdf), graph: graphStatus() });
        } catch (err) {
            logger.error(`${req.method} ${req.originalUrl} failed:`, err);
            res.status(500).json({ error: 'Request failed. Please try again.' });
        }
    });

    // Retry a failed upload using the file kept on disk.
    router.post('/:id/retry', authMiddleware, async (req, res) => {
        try {
            const pdf = await Pdf.findOne({ _id: req.params.id, userId: req.user.id }).lean();
            if (!pdf) return res.status(404).json({ error: 'Not found' });
            if (pdf.status !== 'failed') return res.status(400).json({ error: 'Only failed uploads can be retried' });
            if (!jobs.fileExists(pdf.storedPath)) {
                return res.status(410).json({ error: 'The uploaded file is no longer available. Please upload it again.' });
            }
            await Pdf.updateOne({ _id: pdf._id }, { $set: { status: 'queued', error: null, phase: '', progress: 0 } });
            jobs.enqueueIndex(pdf);
            res.json({ ok: true });
        } catch (err) {
            logger.error(`${req.method} ${req.originalUrl} failed:`, err);
            res.status(500).json({ error: 'Request failed. Please try again.' });
        }
    });

    // Build (or rebuild) the knowledge graph for an already-indexed PDF.
    router.post('/:id/build-graph', authMiddleware, async (req, res) => {
        try {
            const pdf = await Pdf.findOne({ _id: req.params.id, userId: req.user.id }).lean();
            if (!pdf) return res.status(404).json({ error: 'Not found' });
            if (!graph.isGraphConfigured()) {
                return res.status(400).json({ error: 'Neo4j is not configured on the server' });
            }
            if (pdf.status !== 'indexed') {
                return res.status(400).json({ error: 'The PDF must finish indexing before a graph can be built' });
            }
            // If the database is connected, refuse early when it is full. If it is
            // not, queue anyway: the job connects (or waits and retries) itself.
            if (graph.getDriver()) {
                const capacity = await graph.checkCapacity();
                if (!capacity.ok) return res.status(507).json({ error: capacity.message });
            }

            await Pdf.updateOne({ _id: pdf._id }, { $set: { phase: 'graph-queued', graphRequested: true, warning: null } });
            jobs.enqueueGraph(pdf);
            res.json({ ok: true, message: 'Graph build queued' });
        } catch (err) {
            logger.error(`${req.method} ${req.originalUrl} failed:`, err);
            res.status(500).json({ error: 'Request failed. Please try again.' });
        }
    });

    router.delete('/:id', authMiddleware, async (req, res) => {
        try {
            const pdf = await Pdf.findOne({ _id: req.params.id, userId: req.user.id }).lean();
            if (!pdf) return res.status(404).json({ error: 'Not found' });
            await Pdf.deleteOne({ _id: pdf._id });
            // File, vectors, chunks and graph data. A job still running for this
            // PDF notices the deletion and cleans up after itself.
            await jobs.cleanupDocument(pdf);
            res.json({ ok: true });
        } catch (err) {
            logger.error(`${req.method} ${req.originalUrl} failed:`, err);
            res.status(500).json({ error: 'Request failed. Please try again.' });
        }
    });

    return router;
}
