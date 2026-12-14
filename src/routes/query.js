import express from 'express';
import { PineconeStore } from '@langchain/pinecone';
import { HumanMessage, AIMessage } from '@langchain/core/messages';
import { User } from '../models/User.js';
import { Pdf, graphState } from '../models/Pdf.js';
import { authMiddleware } from '../middleware/auth.js';
import { rateLimit, formatWait } from '../middleware/rateLimit.js';
import { withDisplayNames } from '../utils/displayNames.js';
import { logger } from '../utils/logger.js';
import {
    createEmbeddingModel,
    createChatModel,
    createPineconeClient,
    getScoreThreshold,
    assertIndexCompatible,
    isNotFoundError,
    QUESTIONS_PER_MINUTE,
    QUESTIONS_PER_DAY,
} from '../config.js';
import { createChatSession } from '../retrieval/query.js';
import * as graph from '../graph/graph.js';

const UI_GREETING = 'Hi! Ask me anything about your indexed PDFs.';
const NO_DOCUMENTS = 'No documents are indexed yet. Please upload a PDF first, then ask your question.';
const MAX_QUESTION_CHARS = 4000;

function sanitizeHistory(history) {
    if (!Array.isArray(history)) return [];
    return history
        .filter((m) => m && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string')
        .filter((m) => !m.local && m.content !== UI_GREETING && !(m.role === 'assistant' && m.content.startsWith('Error: ')))
        .map((m) => ({ role: m.role, content: m.content }));
}

/**
 * Which documents a question may use.
 *
 * `queryable`: the user's searchable PDFs (indexed, or indexed with a graph
 * being built). `documents`: those narrowed to the ids selected in the UI;
 * ids that are not among the user's queryable PDFs are ignored, so a request
 * can never reach another user's document. Tools only see `documents`.
 *
 * @param {Array<object>} userPdfs the user's Pdf records, with displayName
 * @param {unknown} selectedIds documentIds from the request body
 */
export function documentScope(userPdfs, selectedIds) {
    const queryable = userPdfs
        .filter((p) => p.status === 'indexed' || (p.status === 'indexing' && p.phase === 'graph'))
        .map((p) => ({
            name: p.displayName,
            documentId: p._id.toString(),
            pageCount: p.pageCount || 0,
            chunkCount: p.chunkCount || 0,
            graphState: graphState(p),
        }));
    const selected = new Set(Array.isArray(selectedIds) ? selectedIds.map(String) : []);
    const chosen = queryable.filter((d) => selected.has(d.documentId));
    return { queryable, documents: chosen.length ? chosen : queryable };
}

/**
 * /api/query: answer a question about the user's indexed PDFs.
 *
 * @param {{ chunkCache: ReturnType<import('../retrieval/chunkCache.js').createChunkCache>, sharedIndexName: string }} deps
 */
export function createQueryRouter({ chunkCache, sharedIndexName }) {
    const router = express.Router();

    // Every question costs several paid model calls.
    const byUser = (req) => req.user.id;
    const perMinute = rateLimit({ windowMs: 60 * 1000, max: QUESTIONS_PER_MINUTE, key: byUser,
        message: (s) => `You are asking questions too quickly. Please wait ${formatWait(s)}.` });
    const perDay = rateLimit({ windowMs: 24 * 60 * 60 * 1000, max: QUESTIONS_PER_DAY, key: byUser,
        message: (s) => `You have reached the limit of ${QUESTIONS_PER_DAY} questions per day. Please try again in ${formatWait(s)}.` });

    // Clients are stateless; build them once instead of on every question.
    let clients = null;
    const getClients = () => (clients ??= {
        pinecone: createPineconeClient(),
        embeddings: createEmbeddingModel(),
        chat: createChatModel(),
    });

    // The shared index's configuration rarely changes; check it at most every
    // few minutes instead of on every question.
    let indexCheck = { at: 0, promise: null };
    function checkSharedIndex(pinecone) {
        if (indexCheck.promise && Date.now() - indexCheck.at < 5 * 60 * 1000) return indexCheck.promise;
        indexCheck = {
            at: Date.now(),
            promise: pinecone.describeIndex(sharedIndexName)
                .then((index) => {
                    assertIndexCompatible(index, sharedIndexName);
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

    router.post('/', authMiddleware, perMinute, perDay, async (req, res) => {
        const { question, history = [], documentIds } = req.body || {};
        if (typeof question !== 'string' || !question.trim()) {
            return res.status(400).json({ error: 'question is required' });
        }
        if (question.length > MAX_QUESTION_CHARS) {
            return res.status(400).json({ error: `Questions are limited to ${MAX_QUESTION_CHARS} characters.` });
        }
        try {
            // Documents the user may query. Display names are computed over all of
            // the user's PDFs so they match what the dashboard shows. (Both
            // lookups are keyed by the token's user id, so they run at once.)
            const [user, pdfs] = await Promise.all([
                User.findById(req.user.id).select('tenantKey').lean(),
                Pdf.find({ userId: req.user.id })
                    .select('originalName createdAt status phase pageCount chunkCount graphEnabled graphRequested warning')
                    .lean(),
            ]);
            if (!user) return res.status(404).json({ error: 'User not found' });

            // Only real conversation turns are sent to the model: UI-only messages
            // (the greeting, error bubbles) are dropped.
            const priorTurns = sanitizeHistory(history);
            const reply = (answer) => res.json({ answer });

            const { queryable, documents } = documentScope(withDisplayNames(pdfs), documentIds);
            if (queryable.length === 0) return reply(NO_DOCUMENTS);

            const { pinecone, embeddings, chat } = getClients();
            if (!(await checkSharedIndex(pinecone))) return reply(NO_DOCUMENTS);

            const vectorStore = await PineconeStore.fromExistingIndex(embeddings, {
                pineconeIndex: pinecone.Index(sharedIndexName),
                namespace: user.tenantKey,
            });

            // Always filter vectors to known, indexed documents of this user.
            const documentFilter = { documentId: { $in: documents.map((d) => d.documentId) } };

            // If Neo4j is not connected (still waking up, or dropped), start a
            // background reconnect and answer without graph tools rather than
            // making the user wait for the database.
            if (graph.isGraphConfigured() && !graph.getDriver()) graph.ensureGraphConnected();

            // Cached per user across questions; tools restrict it to `documents`.
            const chunkStore = await chunkCache.get(user._id.toString(), queryable);

            const session = createChatSession({
                vectorStore,
                model: chat,
                scoreThreshold: getScoreThreshold(),
                tenantKey: user.tenantKey,
                documentFilter,
                documents,
                chunkStore,
            });
            session.loadHistory(priorTurns.map((m) => (
                m.role === 'user' ? new HumanMessage(m.content) : new AIMessage(m.content)
            )));

            reply(await session.ask(question.trim()));
        } catch (err) {
            logger.error('Query error:', err);
            res.status(500).json({ error: 'Something went wrong while answering. Please try again.' });
        }
    });

    return router;
}
