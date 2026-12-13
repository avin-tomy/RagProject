import express from 'express';
import { PineconeStore } from '@langchain/pinecone';
import { HumanMessage, AIMessage } from '@langchain/core/messages';
import { User } from '../models/User.js';
import { Pdf, graphState } from '../models/Pdf.js';
import { authMiddleware } from '../middleware/auth.js';
import { matchDocument } from '../utils/documentMatcher.js';
import { withDisplayNames } from '../utils/displayNames.js';
import {
    createEmbeddingModel,
    createChatModel,
    createRewriteModel,
    createPineconeClient,
    getScoreThreshold,
    assertIndexCompatible,
    isNotFoundError,
} from '../config.js';
import { createChatSession } from '../retrieval/query.js';
import * as graph from '../graph/graph.js';

const UI_GREETING = 'Hi! Ask me anything about your indexed PDFs.';
const NO_DOCUMENTS = 'No documents are indexed yet. Please upload a PDF first, then ask your question.';

function sanitizeHistory(history) {
    if (!Array.isArray(history)) return [];
    return history
        .filter((m) => m && (m.role === 'user' || m.role === 'assistant') && typeof m.content === 'string')
        .filter((m) => !m.local && m.content !== UI_GREETING && !(m.role === 'assistant' && m.content.startsWith('Error: ')))
        .map((m) => ({ role: m.role, content: m.content }));
}

/**
 * /api/query: answer a question about the user's indexed PDFs.
 *
 * @param {{ chunkCache: ReturnType<import('../retrieval/chunkCache.js').createChunkCache>, sharedIndexName: string }} deps
 */
export function createQueryRouter({ chunkCache, sharedIndexName }) {
    const router = express.Router();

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

    router.post('/', authMiddleware, async (req, res) => {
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
            if (queryable.length === 0) return reply(NO_DOCUMENTS);

            const pinecone = createPineconeClient();
            if (!(await checkSharedIndex(pinecone))) return reply(NO_DOCUMENTS);

            const embeddingModel = createEmbeddingModel({ purpose: 'query' });
            const vectorStore = await PineconeStore.fromExistingIndex(embeddingModel, {
                pineconeIndex: pinecone.Index(sharedIndexName),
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

            // If Neo4j is not connected (still waking up, or dropped), start a
            // background reconnect and answer without graph tools rather than
            // making the user wait for the database.
            if (graph.isGraphConfigured() && !graph.getDriver()) graph.ensureGraphConnected();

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

    return router;
}
