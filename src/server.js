import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import mongoose from 'mongoose';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { mkdirSync } from 'node:fs';

import { loadChunksForPdfs } from './models/Chunk.js';
import {
    getJwtSecret,
    getSharedIndexName,
    INDEX_CONCURRENCY,
    INDEX_CONCURRENCY_PER_USER,
    GRAPH_JOB_CONCURRENCY,
    CHUNK_CACHE_MAX_USERS,
    CHUNK_CACHE_MAX_MB,
    CHUNK_CACHE_TTL_MINUTES,
} from './config.js';
import { createJobQueue } from './jobs/jobQueue.js';
import { createPdfJobs } from './jobs/pdfJobs.js';
import { createChunkCache } from './retrieval/chunkCache.js';
import * as graph from './graph/graph.js';
import { createAuthRouter } from './routes/auth.js';
import { createPdfRouter } from './routes/pdfs.js';
import { createQueryRouter } from './routes/query.js';
import { logger } from './utils/logger.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const UPLOADS_DIR = path.join(__dirname, '..', 'uploads');
const FRONTEND_DIST = path.join(__dirname, '..', 'frontend', 'dist');
mkdirSync(UPLOADS_DIR, { recursive: true });

// ---------- Required configuration ----------
// The knowledge graph (Neo4j) is a core feature: relationship questions
// depend on it. Missing credentials are a setup error, so fail fast. (A
// configured but temporarily unreachable database is handled differently:
// the server runs and graph builds wait and retry.)
try {
    getJwtSecret();
} catch (err) {
    console.error(err.message);
    process.exit(1);
}
const REQUIRED_ENV = ['MONGODB_URI', 'OPENROUTER_API_KEY', 'PINECONE_API_KEY', 'NEO4J_URI', 'NEO4J_USERNAME', 'NEO4J_PASSWORD'];
const missingEnv = REQUIRED_ENV.filter((name) => !process.env[name]?.trim());
if (missingEnv.length) {
    console.error(
        `Missing required environment variable(s): ${missingEnv.join(', ')}. ` +
        'Set them in .env (local) or in Railway → Variables. See .env.example.'
    );
    process.exit(1);
}

const PORT = process.env.PORT || 3001;
const ALLOWED_ORIGINS = (process.env.CORS_ORIGINS || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);

// All users share one Pinecone index; each user has their own namespace
// (user.tenantKey, also the scope of the user's data in Neo4j).
const SHARED_INDEX_NAME = getSharedIndexName();

// ---------- Background jobs, caches ----------
const queue = createJobQueue({
    concurrency: INDEX_CONCURRENCY,
    perUserConcurrency: INDEX_CONCURRENCY_PER_USER,
});
// Graph builds take many minutes; in their own queue they never delay the
// indexing that makes a newly uploaded PDF searchable. (Their model calls
// share one server-wide limit, GRAPH_CONCURRENCY.)
const graphQueue = createJobQueue({
    concurrency: GRAPH_JOB_CONCURRENCY,
    perUserConcurrency: 1,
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
    graphQueue,
    sharedIndexName: SHARED_INDEX_NAME,
    onDocumentsChanged: (userId) => chunkCache.invalidate(userId),
});

// ---------- Databases ----------
try {
    await mongoose.connect(process.env.MONGODB_URI);
    logger.info('Connected to MongoDB Atlas');

    // Neo4j connects in the background so the site is up immediately, even
    // while a paused hosted instance (e.g. Aura Free) takes ~30 s to wake.
    // Graph jobs wait for the connection; requests made before it is ready
    // answer without graph tools. The keep-alive also stops idle instances
    // from pausing.
    graph.configureGraph({
        uri: process.env.NEO4J_URI.trim(),
        username: process.env.NEO4J_USERNAME.trim(),
        password: process.env.NEO4J_PASSWORD,
    });
    graph.ensureGraphConnected({ force: true }).then((driver) => {
        if (!driver) {
            logger.warn(
                'Neo4j is configured but not reachable right now (check NEO4J_URI/credentials, or resume a paused ' +
                'Aura instance). The app keeps running; graph builds will wait and reconnect automatically.'
            );
        }
    });
    graph.startKeepAlive();

    // Re-queue uploads and graph builds interrupted by a restart.
    try {
        await jobs.recoverJobs();
    } catch (err) {
        logger.warn('Could not recover pending jobs:', err.message);
    }
} catch (err) {
    console.error('Failed to connect to MongoDB:', err.message);
    process.exit(1);
}

// ---------- HTTP ----------
const app = express();
// Behind Railway's proxy: use the client's address (X-Forwarded-For) for
// per-IP rate limits instead of the proxy's.
app.set('trust proxy', 1);
app.use(cors({
    origin: (origin, cb) => {
        if (!origin) return cb(null, true); // same-origin / curl
        if (ALLOWED_ORIGINS.length === 0 || ALLOWED_ORIGINS.includes(origin)) return cb(null, true);
        return cb(new Error('Not allowed by CORS'));
    },
    credentials: true,
}));
app.use(express.json({ limit: '1mb' }));

app.use('/api/auth', createAuthRouter());
app.use('/api/pdfs', createPdfRouter({ jobs, uploadsDir: UPLOADS_DIR }));
app.use('/api/query', createQueryRouter({ chunkCache, sharedIndexName: SHARED_INDEX_NAME }));
app.get('/api/health', (_req, res) => res.json({
    ok: true,
    graphConnected: Boolean(graph.getDriver()),
    queue: queue.stats(),
    graphQueue: graphQueue.stats(),
    chunkCache: chunkCache.stats(),
}));

// Serve the built frontend (single-service deploy).
app.use(express.static(FRONTEND_DIST));
app.use((req, res, next) => {
    if (req.path.startsWith('/api')) return next();
    res.sendFile(path.join(FRONTEND_DIST, 'index.html'), (err) => {
        if (err) next();
    });
});

const server = app.listen(PORT, () => {
    logger.info(`RAG API listening on http://localhost:${PORT} (Pinecone index "${SHARED_INDEX_NAME}")`);
});

async function shutdown(signal) {
    logger.info(`Received ${signal}, shutting down gracefully...`);
    await new Promise((resolve) => server.close(resolve));
    try { await mongoose.disconnect(); } catch { /* ignore */ }
    try { await graph.closeGraph(); } catch { /* ignore */ }
    process.exit(0);
}
process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('SIGINT', () => shutdown('SIGINT'));
process.on('unhandledRejection', (err) => console.error('Unhandled rejection:', err));
process.on('uncaughtException', (err) => { console.error('Uncaught exception:', err); process.exit(1); });
