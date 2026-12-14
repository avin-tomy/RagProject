import 'dotenv/config';
import { ChatOpenAI, OpenAIEmbeddings } from '@langchain/openai';
import { Pinecone } from '@pinecone-database/pinecone';

// All models (chat, embeddings, entity extraction) are served by OpenRouter
// through its OpenAI-compatible API. Only OPENROUTER_API_KEY is needed.
const OPENROUTER_BASE_URL = 'https://openrouter.ai/api/v1';

function positiveIntEnv(name, fallback) {
    const n = Number(process.env[name]);
    return Number.isInteger(n) && n > 0 ? n : fallback;
}

// Model names — overridable via env for easy experimentation.
export const EMBEDDING_MODEL = process.env.EMBEDDING_MODEL ||
    process.env.OPENROUTER_EMBEDDING_MODEL ||
    'perplexity/pplx-embed-v1-0.6b';

// Must match the Pinecone index dimension (1024 for the default embedding model).
export const EMBEDDING_DIMENSION = Number(process.env.EMBEDDING_DIMENSION) || 1024;

export const INDEX_METRIC = 'cosine';

export const CHAT_MODEL = process.env.CHAT_MODEL ||
    process.env.OPENROUTER_CHAT_MODEL ||
    'inclusionai/ling-3.0-flash';

export const DEFAULT_SCORE_THRESHOLD = 0.1;
export const DEFAULT_TOP_K = Number(process.env.TOP_K) || 6;
export const DEFAULT_MAX_HISTORY_MESSAGES = 10;

// How many tool-calling rounds the agent may take per question.
export const AGENT_MAX_STEPS = positiveIntEnv('AGENTIC_MAX_STEPS', 8);

// ---- Multi-user / multi-PDF limits (all overridable via env) ----
// PDFs a user may keep in their workspace.
export const MAX_PDFS_PER_USER = positiveIntEnv('MAX_PDFS_PER_USER', 50);
// PDFs a user may have waiting or indexing at the same time.
export const MAX_PENDING_PER_USER = positiveIntEnv('MAX_PENDING_PER_USER', 10);
// Indexing jobs running at once on this server, and per user.
export const INDEX_CONCURRENCY = positiveIntEnv('INDEX_CONCURRENCY', 2);
export const INDEX_CONCURRENCY_PER_USER = positiveIntEnv('INDEX_CONCURRENCY_PER_USER', 1);
// Knowledge-graph builds (which take many minutes) run in their own queue, so
// they never hold up vector indexing, which makes a PDF searchable.
export const GRAPH_JOB_CONCURRENCY = positiveIntEnv('GRAPH_JOB_CONCURRENCY', 2);
// Entity-extraction LLM calls in flight across all graph builds on this server.
export const GRAPH_CONCURRENCY = positiveIntEnv('GRAPH_CONCURRENCY', 8);
// Stop building new graphs before the Neo4j instance runs out of space
// (Neo4j Aura Free allows 200k nodes / 400k relationships).
export const GRAPH_MAX_NODES = positiveIntEnv('GRAPH_MAX_NODES', 180000);
export const GRAPH_MAX_RELATIONSHIPS = positiveIntEnv('GRAPH_MAX_RELATIONSHIPS', 360000);
// In-memory chunk cache for keyword search / page reads.
export const CHUNK_CACHE_MAX_USERS = positiveIntEnv('CHUNK_CACHE_MAX_USERS', 50);
export const CHUNK_CACHE_MAX_MB = positiveIntEnv('CHUNK_CACHE_MAX_MB', 200);
export const CHUNK_CACHE_TTL_MINUTES = positiveIntEnv('CHUNK_CACHE_TTL_MINUTES', 15);
// Usage limits: every question costs several paid model calls.
export const QUESTIONS_PER_MINUTE = positiveIntEnv('QUESTIONS_PER_MINUTE', 6);
export const QUESTIONS_PER_DAY = positiveIntEnv('QUESTIONS_PER_DAY', 100);
// Login / signup attempts per IP address.
export const AUTH_ATTEMPTS_PER_15_MIN = positiveIntEnv('AUTH_ATTEMPTS_PER_15_MIN', 20);
export const SIGNUPS_PER_IP_PER_DAY = positiveIntEnv('SIGNUPS_PER_IP_PER_DAY', 5);
// Failed uploads keep their file for "Retry" this long.
export const FAILED_UPLOAD_RETENTION_DAYS = positiveIntEnv('FAILED_UPLOAD_RETENTION_DAYS', 7);

export const INDEX_NAME_PATTERN = /^[a-z0-9](?:[a-z0-9-]{0,43}[a-z0-9])?$/;

export function requireEnv(name) {
    const value = process.env[name];
    if (typeof value !== 'string' || value.trim() === '') {
        throw new Error(`${name} is not set in .env`);
    }
    return value.trim();
}

/** Secret for signing login tokens; at least 32 characters. */
export function getJwtSecret() {
    const secret = process.env.JWT_SECRET;
    if (!secret || secret.length < 32) {
        throw new Error('JWT_SECRET must be set to a strong secret of at least 32 characters');
    }
    return secret;
}

export const DEFAULT_SHARED_INDEX_NAME = 'rag-shared';

/**
 * The single Pinecone index used by the web app. Every user's vectors live in
 * their own namespace inside it (Pinecone limits how many indexes a project
 * may have, so one index per user does not scale).
 */
export function getSharedIndexName() {
    const name = process.env.PINECONE_INDEX_NAME?.trim() || DEFAULT_SHARED_INDEX_NAME;
    if (!INDEX_NAME_PATTERN.test(name)) {
        throw new Error(
            `PINECONE_INDEX_NAME "${name}" is invalid. Use 1-45 lowercase letters, ` +
            'digits, or hyphens, starting and ending with a letter or digit.'
        );
    }
    return name;
}

export function getScoreThreshold() {
    const raw = process.env.SCORE_THRESHOLD;
    if (raw == null || raw.trim() === '') return DEFAULT_SCORE_THRESHOLD;

    const value = Number(raw);
    if (!Number.isFinite(value) || value < -1 || value > 1) {
        throw new Error(`SCORE_THRESHOLD must be a number between -1 and 1 (got "${raw}")`);
    }
    return value;
}

export function getPineconeCloud() {
    return process.env.PINECONE_CLOUD?.trim() || 'aws';
}

export function getPineconeRegion() {
    return process.env.PINECONE_REGION?.trim() || 'us-east-1';
}

export function isNotFoundError(err) {
    return err?.name === 'PineconeNotFoundError' ||
        /\b404\b/.test(err instanceof Error ? err.message : String(err));
}

// Only sent to the embedding API when set explicitly (not every model accepts it).
const EXPLICIT_DIMENSION = Number(process.env.EMBEDDING_DIMENSION) || null;

function openRouterConfiguration() {
    return {
        baseURL: OPENROUTER_BASE_URL,
        defaultHeaders: {
            'HTTP-Referer': 'https://github.com/avin-tomy/RagProject',
            'X-Title': 'RAG Studio',
            'X-OpenRouter-Cache': 'true',
        },
    };
}

// Every model call is already wrapped in withRetry (utils/retry.js), which
// honours Retry-After. LangChain's own retries (6 by default) multiplied with
// it into up to 21 attempts per call, so they are turned off. Timeouts bound
// a hung request (the client default is 10 minutes).
const CLIENT_RETRIES = 0;
const EMBEDDING_TIMEOUT_MS = 60 * 1000;
const CHAT_TIMEOUT_MS = 120 * 1000;
// Reasoning extraction calls take 60-110 s.
const EXTRACTION_TIMEOUT_MS = 6 * 60 * 1000;

export function createEmbeddingModel() {
    return new OpenAIEmbeddings({
        apiKey: requireEnv('OPENROUTER_API_KEY'),
        model: EMBEDDING_MODEL,
        encodingFormat: 'float',
        ...(EXPLICIT_DIMENSION ? { dimensions: EXPLICIT_DIMENSION } : {}),
        maxRetries: CLIENT_RETRIES,
        timeout: EMBEDDING_TIMEOUT_MS,
        configuration: openRouterConfiguration(),
    });
}

export function createChatModel() {
    return new ChatOpenAI({
        apiKey: requireEnv('OPENROUTER_API_KEY'),
        model: CHAT_MODEL,
        temperature: 0.3,
        maxRetries: CLIENT_RETRIES,
        timeout: CHAT_TIMEOUT_MS,
        configuration: openRouterConfiguration(),
    });
}

/**
 * Model for knowledge-graph extraction and people resolution.
 *
 * Reasoning ("thinking") is on by default because it decides graph quality:
 * without it, ling-3.0-flash reversed many family relations (e.g. a son
 * recorded as his father's biological parent) and linked people to objects.
 * It is also what makes graph builds slow: ~90% of each call is hidden
 * reasoning (20-32k output tokens for ~2k of JSON, 60-110 s per call).
 * EXTRACTION_REASONING=false builds about 5x faster with a noticeably less
 * accurate graph.
 */
export function createExtractionModel() {
    const reasoning = String(process.env.EXTRACTION_REASONING || '').trim().toLowerCase() !== 'false';
    return new ChatOpenAI({
        apiKey: requireEnv('OPENROUTER_API_KEY'),
        model: process.env.EXTRACTION_MODEL?.trim() || CHAT_MODEL,
        temperature: 0,
        maxRetries: CLIENT_RETRIES,
        timeout: EXTRACTION_TIMEOUT_MS,
        configuration: openRouterConfiguration(),
        modelKwargs: {
            response_format: { type: 'json_object' },
            ...(reasoning ? {} : { reasoning: { enabled: false } }),
        },
    });
}

export function createPineconeClient() {
    return new Pinecone({ apiKey: requireEnv('PINECONE_API_KEY') });
}

export function assertIndexCompatible(index, indexName) {
    if (index.dimension !== EMBEDDING_DIMENSION) {
        throw new Error(
            `Index "${indexName}" has dimension ${index.dimension}, but the embedding model produces ` +
            `${EMBEDDING_DIMENSION}-dimensional vectors. Delete the index or create one with the correct dimension.`
        );
    }

    if (index.metric !== INDEX_METRIC) {
        throw new Error(
            `Index "${indexName}" uses metric "${index.metric}", but this app requires "${INDEX_METRIC}". ` +
            'Delete the index or create one with the correct metric.'
        );
    }
}