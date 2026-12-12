import 'dotenv/config';
import { GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI } from '@langchain/google-genai';
import { ChatOpenAI, OpenAIEmbeddings } from '@langchain/openai';
import { Pinecone } from '@pinecone-database/pinecone';

// Provider selection: 'gemini' (default) or 'openrouter'
export const LLM_PROVIDER = (process.env.LLM_PROVIDER || 'gemini').toLowerCase();

const isOpenRouter = LLM_PROVIDER === 'openrouter';

// Model names — overridable via env for easy experimentation.
export const EMBEDDING_MODEL = process.env.EMBEDDING_MODEL ||
    process.env.OPENROUTER_EMBEDDING_MODEL ||
    (isOpenRouter ? 'perplexity/pplx-embed-v1-0.6b' : 'gemini-embedding-001');

export const EMBEDDING_DIMENSION = Number(process.env.EMBEDDING_DIMENSION) || (isOpenRouter ? 1024 : 3072);

export const INDEX_METRIC = 'cosine';

export const CHAT_MODEL = process.env.CHAT_MODEL ||
    process.env.OPENROUTER_CHAT_MODEL ||
    (isOpenRouter ? 'inclusionai/ling-3.0-flash' : 'gemini-3.8-flash');

export const DEFAULT_SCORE_THRESHOLD = isOpenRouter ? 0.1 : 0.5;
export const DEFAULT_TOP_K = Number(process.env.TOP_K) || 6;
export const DEFAULT_MAX_HISTORY_MESSAGES = 10;

function positiveIntEnv(name, fallback) {
    const n = Number(process.env[name]);
    return Number.isInteger(n) && n > 0 ? n : fallback;
}

// ---- Multi-user / multi-PDF limits (all overridable via env) ----
// PDFs a user may keep in their workspace.
export const MAX_PDFS_PER_USER = positiveIntEnv('MAX_PDFS_PER_USER', 50);
// PDFs a user may have waiting or indexing at the same time.
export const MAX_PENDING_PER_USER = positiveIntEnv('MAX_PENDING_PER_USER', 10);
// Indexing jobs running at once on this server, and per user.
export const INDEX_CONCURRENCY = positiveIntEnv('INDEX_CONCURRENCY', 2);
export const INDEX_CONCURRENCY_PER_USER = positiveIntEnv('INDEX_CONCURRENCY_PER_USER', 1);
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

export function getProviderEnv() {
    if (isOpenRouter) return requireEnv('OPENROUTER_API_KEY');
    return requireEnv('GEMINI_API_KEY');
}

export function getIndexName() {
    const indexName = requireEnv('PINECONE_INDEX_NAME');
    if (!INDEX_NAME_PATTERN.test(indexName)) {
        throw new Error(
            `PINECONE_INDEX_NAME "${indexName}" is invalid. Use 1-45 lowercase letters, ` +
            'digits, or hyphens, starting and ending with a letter or digit.'
        );
    }
    return indexName;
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

const EXPLICIT_DIMENSION = process.env.EMBEDDING_DIMENSION
    ? Number(process.env.EMBEDDING_DIMENSION)
    : null;

// Gemini embeddings are optimized differently for stored passages and for
// search queries; using the matching task type on each side improves recall.
const GEMINI_TASK_TYPES = { document: 'RETRIEVAL_DOCUMENT', query: 'RETRIEVAL_QUERY' };

/**
 * @param {{ purpose?: 'document' | 'query' }} [options]
 */
export function createEmbeddingModel({ purpose } = {}) {
    if (isOpenRouter) {
        return new OpenAIEmbeddings({
            apiKey: requireEnv('OPENROUTER_API_KEY'),
            model: EMBEDDING_MODEL,
            encodingFormat: 'float',
            ...(EXPLICIT_DIMENSION ? { dimensions: EXPLICIT_DIMENSION } : {}),
            configuration: {
                baseURL: 'https://openrouter.ai/api/v1',
                defaultHeaders: {
                    'HTTP-Referer': 'https://github.com/avin-tomy/RagProject',
                    'X-Title': 'RAG Studio',
                    'X-OpenRouter-Cache': 'true',
                },
            },
        });
    }
    return new GoogleGenerativeAIEmbeddings({
        apiKey: requireEnv('GEMINI_API_KEY'),
        model: EMBEDDING_MODEL,
        ...(GEMINI_TASK_TYPES[purpose] ? { taskType: GEMINI_TASK_TYPES[purpose] } : {}),
        ...(EXPLICIT_DIMENSION ? { outputDimensionality: EXPLICIT_DIMENSION } : {}),
    });
}

export function createChatModel() {
    return createChatModelWithTemp(0.3);
}

export function createRewriteModel() {
    return createChatModelWithTemp(0);
}

export function createExtractionModel() {
    if (isOpenRouter) {
        return new ChatOpenAI({
            apiKey: requireEnv('OPENROUTER_API_KEY'),
            model: process.env.EXTRACTION_MODEL?.trim() || CHAT_MODEL,
            temperature: 0,
            configuration: {
                baseURL: 'https://openrouter.ai/api/v1',
                defaultHeaders: {
                    'HTTP-Referer': 'https://github.com/avin-tomy/RagProject',
                    'X-Title': 'RAG Studio',
                    'X-OpenRouter-Cache': 'true',
                },
            },
            modelKwargs: { response_format: { type: 'json_object' } },
        });
    }
    const model = process.env.EXTRACTION_MODEL?.trim() || CHAT_MODEL;
    return new ChatGoogleGenerativeAI({
        apiKey: requireEnv('GEMINI_API_KEY'),
        model,
        temperature: 0,
        responseMimeType: 'application/json',
    });
}

function createChatModelWithTemp(temperature) {
    if (isOpenRouter) {
        return new ChatOpenAI({
            apiKey: requireEnv('OPENROUTER_API_KEY'),
            model: CHAT_MODEL,
            temperature,
            configuration: {
                baseURL: 'https://openrouter.ai/api/v1',
                defaultHeaders: {
                    'HTTP-Referer': 'https://github.com/avin-tomy/RagProject',
                    'X-Title': 'RAG Studio',
                    'X-OpenRouter-Cache': 'true',
                },
            },
        });
    }
    return new ChatGoogleGenerativeAI({
        apiKey: requireEnv('GEMINI_API_KEY'),
        model: CHAT_MODEL,
        temperature,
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