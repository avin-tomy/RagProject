import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import mongoose from 'mongoose';
import bcrypt from 'bcryptjs';
import jwt from 'jsonwebtoken';
import multer from 'multer';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { mkdirSync } from 'node:fs';
import fs from 'node:fs';

import { User } from './models/User.js';
import { Pdf } from './models/Pdf.js';
import { loadChunksForPdfs } from './models/Chunk.js';
import { authMiddleware } from './middleware/auth.js';
import { generateIndexName } from './utils/indexName.js';
import { matchDocument } from './utils/documentMatcher.js';
import { withDisplayNames } from './utils/displayNames.js';
import {
    createEmbeddingModel,
    createChatModel,
    createRewriteModel,
    createPineconeClient,
    getScoreThreshold,
    getSharedIndexName,
    assertIndexCompatible,
    isNotFoundError,
    MAX_PDFS_PER_USER,
    MAX_PENDING_PER_USER,
    INDEX_CONCURRENCY,
    INDEX_CONCURRENCY_PER_USER,
    CHUNK_CACHE_MAX_USERS,
    CHUNK_CACHE_MAX_MB,
    CHUNK_CACHE_TTL_MINUTES,
} from './config.js';
import { PineconeStore } from '@langchain/pinecone';
import { createChatSession } from './query.js';
import { createJobQueue } from './jobQueue.js';
import { createPdfJobs } from './pdfJobs.js';
import { createChunkCache } from './chunkCache.js';
import * as graph from './graph.js';
import { HumanMessage, AIMessage } from '@langchain/core/messages';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const UPLOADS_DIR = path.join(__dirname, '..', 'uploads');
mkdirSync(UPLOADS_DIR, { recursive: true });

const PORT = process.env.PORT || 3001;
const MONGODB_URI = process.env.MONGODB_URI;
const JWT_SECRET = process.env.JWT_SECRET;
if (!JWT_SECRET || JWT_SECRET.length < 32) {
    console.error('JWT_SECRET must be set to a strong secret of at least 32 characters');
    process.exit(1);
}
const ALLOWED_ORIGINS = (process.env.CORS_ORIGINS || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);

// All users share one Pinecone index; each user has their own namespace
// (user.pineconeIndexName, also used as the user's key in Neo4j).
const SHARED_INDEX_NAME = getSharedIndexName();

const app = express();
app.use(cors({
    origin: (origin, cb) => {
        if (!origin) return cb(null, true); // same-origin / curl
        if (ALLOWED_ORIGINS.length === 0 || ALLOWED_ORIGINS.includes(origin)) return cb(null, true);
        return cb(new Error('Not allowed by CORS'));
    },
    credentials: true,
}));
app.use(express.json({ limit: '1mb' }));

const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const storage = multer.diskStorage({
    destination: (_req, _file, cb) => cb(null, UPLOADS_DIR),
    filename: (_req, file, cb) => cb(null, `${Date.now()}-${Math.random().toString(36).slice(2, 8)}-${file.originalname.replace(/[^a-zA-Z0-9._-]/g, '_')}`),
});
const upload = multer({
    storage,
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

// ---------- Background jobs, caches ----------
const queue = createJobQueue({
    concurrency: INDEX_CONCURRENCY,
    perUserConcurrency: INDEX_CONCURRENCY_PER_USER,
});

const chunkCache = createChunkCache({
    maxUsers: CHUNK_CACHE_MAX_USERS,
    maxBytes: CHUNK_CACHE_MAX_MB * 1024 * 1024,
    ttlMs: CHUNK_CACHE_TTL_MINUTES * 60 * 1000,
    loadDocuments: async (documents) => {
        const byPdf = await loadChunksForPdfs(documents.map((d) => d.documentId));
        return documents.map((d) => ({
            documentId: d.documentId,
            name: d.name,
            chunks: byPdf.get(d.documentId) || [],
        }));
    },
});

const jobs = createPdfJobs({
    queue,
    sharedIndexName: SHARED_INDEX_NAME,
    onDocumentsChanged: (userId) => chunkCache.invalidate(userId),
});

// ---------- Required configuration ----------
// The knowledge graph (Neo4j) is a core feature: relationship questions
// depend on it. Missing credentials are a setup error, so fail fast. (A
// configured but temporarily unreachable database is handled differently:
// the server runs and graph builds wait and retry.)
const REQUIRED_ENV = ['MONGODB_URI', 'OPENROUTER_API_KEY', 'PINECONE_API_KEY', 'NEO4J_URI', 'NEO4J_USERNAME', 'NEO4J_PASSWORD'];
const missingEnv = REQUIRED_ENV.filter((name) => !process.env[name]?.trim());
if (missingEnv.length) {
    console.error(
        `Missing required environment variable(s): ${missingEnv.join(', ')}. ` +
        'Set them in .env (local) or in Railway → Variables. See .env.example.'
    );
    process.exit(1);
}

// ---------- Mongo connection ----------
try {
    await mongoose.connect(MONGODB_URI);
    console.log('Connected to MongoDB Atlas');

    try {
        await jobs.migrateEmbeddedChunks();
    } catch (err) {
        console.warn('Could not migrate embedded chunks:', err.message);
    }

    // Neo4j (credentials checked above): connect now if possible, otherwise
    // reconnect automatically later (graph jobs wait for it). The keep-alive
    // also stops idle hosted instances from pausing.
    graph.configureGraph({
        uri: process.env.NEO4J_URI.trim(),
        username: process.env.NEO4J_USERNAME.trim(),
        password: process.env.NEO4J_PASSWORD,
    });
    if (!(await graph.ensureGraphConnected({ force: true }))) {
        console.warn(
            'Neo4j is configured but not reachable right now (check NEO4J_URI/credentials, or resume a paused ' +
            'Aura instance). The app keeps running; graph builds will wait and reconnect automatically.'
        );
    }
    graph.startKeepAlive();

    // Re-queue uploads and graph builds interrupted by a restart.
    try {
        await jobs.recoverJobs();
    } catch (err) {
        console.warn('Could not recover pending jobs:', err.message);
    }
} catch (err) {
    console.error('Failed to connect to MongoDB:', err.message);
    process.exit(1);
}

// ---------- Auth ----------
function signToken(user) {
    return jwt.sign({ id: user._id.toString(), email: user.email }, JWT_SECRET, { expiresIn: '7d' });
}

app.post('/api/auth/signup', async (req, res) => {
    try {
        const { name, email, password } = req.body || {};
        if (!name || !email || !password) return res.status(400).json({ error: 'name, email, password required' });
        if (password.length < 6) return res.status(400).json({ error: 'Password must be at least 6 characters' });

        const exists = await User.findOne({ email: email.toLowerCase() });
        if (exists) return res.status(409).json({ error: 'An account with this email already exists' });

        const passwordHash = await bcrypt.hash(password, 10);
        // Per-user key: Pinecone namespace and Neo4j indexName.
        const pineconeIndexName = generateIndexName();
        const user = await User.create({ name, email, passwordHash, pineconeIndexName });
        const token = signToken(user);
        res.json({ token, user: { id: user._id, name: user.name, email: user.email } });
    } catch (err) {
        console.error('Signup error:', err);
        res.status(500).json({ error: err.message || 'Signup failed' });
    }
});

app.post('/api/auth/login', async (req, res) => {
    try {
        const { email, password } = req.body || {};
        const user = await User.findOne({ email: (email || '').toLowerCase() });
        if (!user) return res.status(401).json({ error: 'Invalid email or password' });
        const ok = await bcrypt.compare(password || '', user.passwordHash);
        if (!ok) return res.status(401).json({ error: 'Invalid email or password' });
        const token = signToken(user);
        res.json({ token, user: { id: user._id, name: user.name, email: user.email } });
    } catch (err) {
        console.error('Login error:', err);
        res.status(500).json({ error: err.message || 'Login failed' });
    }
});

app.get('/api/auth/me', authMiddleware, async (req, res) => {
    try {
        const user = await User.findById(req.user.id).select('-passwordHash');
        if (!user) return res.status(404).json({ error: 'User not found' });
        res.json({ user: { id: user._id, name: user.name, email: user.email } });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// ---------- PDFs ----------
const PENDING_STATUSES = ['uploading', 'queued', 'indexing'];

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
        res.status(500).json({ error: err.message });
    }
}

app.post('/api/pdfs', authMiddleware, checkUploadLimits, uploadSingle, async (req, res) => {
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
            docName: path.basename(req.file.path),
            size: req.file.size,
            status: 'queued',
            graphRequested: buildGraph && graph.isGraphConfigured(),
            graphEnabled: false,
            indexName: user.pineconeIndexName,
            ...(buildGraph && !graph.isGraphConfigured()
                ? { warning: 'Knowledge graph not built: Neo4j is not configured on the server.' }
                : {}),
        });

        jobs.enqueueIndex(pdf);
        res.json({ pdf: serializePdf(pdf.toObject()) });
    } catch (err) {
        await removeUpload();
        console.error('Upload error:', err);
        res.status(500).json({ error: err.message || 'Upload failed' });
    }
});

app.get('/api/pdfs', authMiddleware, async (req, res) => {
    try {
        // Metadata only: the dashboard polls this while anything is indexing.
        const pdfs = await Pdf.find({ userId: req.user.id }).sort({ createdAt: -1 }).lean();
        res.json({ pdfs: withDisplayNames(pdfs).map(serializePdf), graph: await graphStatus() });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

// Retry a failed upload using the file kept on disk.
app.post('/api/pdfs/:id/retry', authMiddleware, async (req, res) => {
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
        res.status(500).json({ error: err.message });
    }
});

// ---------- Build graph for an already-indexed PDF ----------
app.post('/api/pdfs/:id/build-graph', authMiddleware, async (req, res) => {
    try {
        const pdf = await Pdf.findOne({ _id: req.params.id, userId: req.user.id }).lean();
        if (!pdf) return res.status(404).json({ error: 'Not found' });
        if (!graph.isGraphConfigured()) {
            return res.status(400).json({ error: 'Neo4j is not configured on the server' });
        }
        if (pdf.status !== 'indexed') {
            return res.status(400).json({ error: 'The PDF must finish indexing before a graph can be built' });
        }
        // If the database is reachable, refuse early when it is full. If it is
        // not reachable, queue anyway: the job waits and retries.
        if (await graph.ensureGraphConnected({ force: true })) {
            const capacity = await graph.checkCapacity();
            if (!capacity.ok) return res.status(507).json({ error: capacity.message });
        }

        await Pdf.updateOne({ _id: pdf._id }, { $set: { phase: 'graph-queued', graphRequested: true, warning: null } });
        jobs.enqueueGraph(pdf);
        res.json({ ok: true, message: 'Graph build queued' });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

app.delete('/api/pdfs/:id', authMiddleware, async (req, res) => {
    try {
        const pdf = await Pdf.findOne({ _id: req.params.id, userId: req.user.id }).lean();
        if (!pdf) return res.status(404).json({ error: 'Not found' });
        await Pdf.deleteOne({ _id: pdf._id });
        // File, vectors, chunks and graph data. A job still running for this
        // PDF notices the deletion and cleans up after itself.
        await jobs.cleanupDocument(pdf);
        res.json({ ok: true });
    } catch (err) {
        res.status(500).json({ error: err.message });
    }
});

async function graphStatus() {
    const configured = graph.isGraphConfigured();
    const connected = configured && Boolean(await graph.ensureGraphConnected());
    return { configured, connected };
}

function graphState(p) {
    if (p.phase === 'graph') return 'building';
    if (p.phase === 'graph-queued') return 'queued';
    if (p.graphEnabled) return p.warning ? 'incomplete' : 'ready';
    return p.graphRequested && p.warning ? 'failed' : 'none';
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

function formatSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + ' KB';
    return (bytes / 1024 / 1024).toFixed(2) + ' MB';
}

const UI_GREETING = 'Hi! Ask me anything about your indexed PDFs.';

function sanitizeHistory(history) {
    if (!Array.isArray(history)) return [];
    return history
        .filter((m) => m && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string')
        .filter((m) => !m.local && m.content !== UI_GREETING && !(m.role === 'assistant' && m.content.startsWith('Error: ')))
        .map((m) => ({ role: m.role, content: m.content }));
}

// The shared index's configuration rarely changes; check it at most every
// few minutes instead of on every question.
let indexCheck = { at: 0, promise: null };
function checkSharedIndex(pinecone) {
    if (indexCheck.promise && Date.now() - indexCheck.at < 5 * 60 * 1000) return indexCheck.promise;
    indexCheck = {
        at: Date.now(),
        promise: pinecone.describeIndex(SHARED_INDEX_NAME)
            .then((index) => {
                assertIndexCompatible(index, SHARED_INDEX_NAME);
                return true;
            })
            .catch((err) => {
                indexCheck = { at: 0, promise: null };
                if (isNotFoundError(err)) return false;
                throw err;
            }),
    };
    return indexCheck.promise;
}

// ---------- Query ----------
app.post('/api/query', authMiddleware, async (req, res) => {
    const { question, history = [], documentIds } = req.body || {};
    if (typeof question !== 'string' || !question.trim()) {
        return res.status(400).json({ error: 'question is required' });
    }
    try {
        const user = await User.findById(req.user.id);
        if (!user) return res.status(404).json({ error: 'User not found' });

        // Only real conversation turns are sent to the model: UI-only messages
        // (the greeting, error bubbles) are dropped.
        const priorTurns = sanitizeHistory(history);
        const reply = (answer) => res.json({
            answer,
            history: [...priorTurns, { role: 'user', content: question.trim() }, { role: 'assistant', content: answer }],
        });

        // Documents the user may query. Display names are computed over all of
        // the user's PDFs so they match what the dashboard shows.
        const allPdfs = withDisplayNames(await Pdf.find({ userId: user._id })
            .select('originalName createdAt status phase pageCount chunkCount graphEnabled graphRequested warning')
            .lean());
        const queryable = allPdfs
            .filter((p) => p.status === 'indexed' || (p.status === 'indexing' && p.phase === 'graph'))
            .map((p) => ({
                name: p.displayName,
                documentId: p._id.toString(),
                pageCount: p.pageCount || 0,
                chunkCount: p.chunkCount || 0,
                graphState: graphState(p),
            }));
        if (queryable.length === 0) {
            return reply('No documents are indexed yet. Please upload a PDF first, then ask your question.');
        }

        const pinecone = createPineconeClient();
        if (!(await checkSharedIndex(pinecone))) {
            return reply('No documents are indexed yet. Please upload a PDF first, then ask your question.');
        }

        const embeddingModel = createEmbeddingModel({ purpose: 'query' });
        const vectorStore = await PineconeStore.fromExistingIndex(embeddingModel, {
            pineconeIndex: pinecone.Index(SHARED_INDEX_NAME),
            namespace: user.pineconeIndexName,
        });

        // Agentic retrieval is the default; set AGENTIC_RAG=false to use the
        // single-shot retrieval path instead.
        const agentic = process.env.AGENTIC_RAG !== 'false';

        // Restrict to the documents the user selected in the UI (ignoring ids
        // that are not theirs). Tools only see this set, so the agent cannot
        // search outside the selection.
        let documents = queryable;
        const selected = Array.isArray(documentIds) ? new Set(documentIds.map(String)) : null;
        if (selected && selected.size) {
            const chosen = documents.filter((d) => selected.has(d.documentId));
            if (chosen.length) documents = chosen;
        }

        // In single-shot mode, narrow to one document only when the question
        // clearly names exactly one and is not comparative. The agent makes
        // this decision itself through the tools' "document" parameter.
        if (!agentic && documents.length > 1) {
            const match = matchDocument(question, documents);
            if (match.matched) documents = [match.matched];
        }

        // Always filter vectors to known, indexed documents of this user.
        const documentFilter = { documentId: { $in: documents.map((d) => d.documentId) } };

        // Reconnect to Neo4j if it dropped (rate-limited), so graph tools are
        // available whenever the database is reachable.
        if (graph.isGraphConfigured()) await graph.ensureGraphConnected();

        // Cached per user across questions; tools restrict it to `documents`.
        const chunkStore = await chunkCache.get(user._id.toString(), queryable);

        const session = createChatSession({
            vectorStore,
            model: createChatModel(),
            rewriteModel: createRewriteModel(),
            scoreThreshold: getScoreThreshold(),
            streaming: false, agentic, indexName: user.pineconeIndexName,
            documentFilter,
            documents,
            chunkStore,
        });

        session.loadHistory(priorTurns.map((m) => (
            m.role === 'user' ? new HumanMessage(m.content) : new AIMessage(m.content)
        )));

        await session.chatting(question.trim());

        const last = session.chatHistory[session.chatHistory.length - 1];
        // Return the full conversation; only the model's prompt is pruned.
        reply((last && last.content) ? String(last.content) : '');
    } catch (err) {
        console.error('Query error:', err);
        const msg = err.message || 'Query failed';
        const clientError = /does not exist|incompatible|dimension|SCORE_THRESHOLD|not found/i.test(msg);
        res.status(clientError ? 400 : 500).json({ error: msg });
    }
});

app.get('/api/health', (_req, res) => res.json({ ok: true, queue: queue.stats(), chunkCache: chunkCache.stats() }));

// Serve frontend (single-folder deploy)
const FRONTEND_DIST = path.join(__dirname, '..', 'frontend', 'dist');
app.use(express.static(FRONTEND_DIST));
app.use((req, res, next) => {
    if (req.path.startsWith('/api')) return next();
    res.sendFile(path.join(FRONTEND_DIST, 'index.html'), (err) => {
        if (err) next();
    });
});

const server = app.listen(PORT, () => {
    console.log(`RAG API listening on http://localhost:${PORT} (Pinecone index "${SHARED_INDEX_NAME}")`);
});

async function shutdown(signal) {
    console.log(`Received ${signal}, shutting down gracefully...`);
    await new Promise((resolve) => server.close(resolve));
    try { await mongoose.disconnect(); } catch { /* ignore */ }
    try { await graph.closeGraph(); } catch { /* ignore */ }
    process.exit(0);
}
process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('SIGINT', () => shutdown('SIGINT'));
process.on('unhandledRejection', (err) => console.error('Unhandled rejection:', err));
process.on('uncaughtException', (err) => { console.error('Uncaught exception:', err); process.exit(1); });
