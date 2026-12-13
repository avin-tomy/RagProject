import { ChatPromptTemplate, MessagesPlaceholder } from '@langchain/core/prompts';
import { StringOutputParser } from '@langchain/core/output_parsers';
import { HumanMessage, AIMessage, SystemMessage, ToolMessage } from '@langchain/core/messages';
import {
    createChatModel,
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_TOP_K,
    DEFAULT_MAX_HISTORY_MESSAGES,
} from '../config.js';
import {
    withRetry,
    errorMessage,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_RETRY_BASE_DELAY_MS,
} from '../utils/retry.js';
import { createSearchTool, createGraphTool, createDocumentListTool, createCompareDocumentsTool, createPageContentTool, createExtractTablesTool, createCalculatorTool, createRelatedEntitiesTool, createExploreRelationshipTool } from './tools.js';
import * as graph from '../graph/graph.js';
import { parsePageNumber, isSimplePageQuestion } from '../utils/documentMatcher.js';
import { pageRange } from '../utils/pageRange.js';
import { formatScoreRange } from '../utils/scoreRange.js';

// Full text of a failed call, including provider details that OpenRouter
// nests under error.metadata.raw (its top-level message is generic).
function errorDetails(result) {
    const err = result?.error;
    const parts = [result?.message, err?.message];
    for (const extra of [err?.error, err?.error?.metadata?.raw, err?.cause?.message]) {
        if (extra) parts.push(typeof extra === 'string' ? extra : JSON.stringify(extra));
    }
    return parts.filter(Boolean).join(' ');
}

// Models (by name) that rejected tool_choice "required"; they get automatic
// tool choice from then on.
const NO_FORCED_TOOL_CHOICE = new Set();

const GRAPH_STATE_LABELS = {
    ready: 'ready',
    incomplete: 'ready but incomplete',
    building: 'being built (partial)',
    queued: 'not built yet',
    failed: 'not available',
    none: 'not built',
};

export const FALLBACK_ANSWER = "I don't have enough information to answer that question.";

function toText(content) {
    if (typeof content === 'string') return content;
    if (Array.isArray(content)) {
        return content.map((c) => (typeof c === 'string' ? c : (c?.text ?? c?.content ?? ''))).join('');
    }
    if (content && typeof content === 'object') return content.text ?? content.content ?? String(content);
    return String(content ?? '');
}

const ANSWER_SYSTEM_TEXT = `You are a helpful assistant answering questions based on the provided documentation.

Instructions:
- Answer using ONLY the information in the context below and the conversation above.
- If no passage supports any part of the answer, say "I don't have enough information to answer that question."
- If only part of the answer is available, state what is known and what is missing rather than saying you have no information at all.
- For multi-part or relational questions, address every sub-part explicitly; do not collapse them into a single vague statement.
- Cite the page number(s) supporting each claim using the [Page N] labels from the context (e.g., "According to [Page 5]..."). Cite a page for EVERY factual claim, including names, dates, and figures.
- When multiple documents are present, also cite the source filename for each claim.
- Be concise and clear.
- Use code examples from the context if relevant.
- Do not speculate or add information not present in the context.
- Preserve numbers, dates, and units exactly as written.`;

// cache_control lets OpenRouter providers that support prompt caching reuse
// the long, static system prompt across requests.
const answerSystemMessage = new SystemMessage({ content: [{ type: 'text', text: ANSWER_SYSTEM_TEXT, cache_control: { type: 'ephemeral' } }] });

const answerPrompt = ChatPromptTemplate.fromMessages([
    answerSystemMessage,
    new MessagesPlaceholder('chat_history'),
    ['human', 'Context from the documentation:\n{context}\n\nQuestion: {question}\n\nAnswer:'],
]);

const rewritePrompt = ChatPromptTemplate.fromMessages([
    ['system',
`Given the conversation and a follow-up question, rewrite the follow-up question
as a standalone question for searching documentation.

Rules:
- Keep the user's original meaning and intent.
- Resolve pronouns and references (it, they, this, that, the above, etc.) using the conversation.
- Preserve document names, named entities, and numeric values exactly.
- If the follow-up is complex or relational, preserve all of its parts, conditions, and comparisons.
- If the follow-up is already standalone, return it unchanged.
- If the follow-up introduces a new, unrelated topic, return it unchanged.
- If the follow-up says the answer is in the document or asks for more thoroughness, broaden the search query to cover all relevant aspects.
- Return ONLY the rewritten question, with no explanation.`],
    new MessagesPlaceholder('chat_history'),
    ['human', 'Follow-up question: {question}\nStandalone question:'],
]);

const FOLLOW_UP_PATTERNS = [
    /^(and|also|but|so|then|what about|how about|what else|anything else|why|how so)\b/i,
    /\b(it|its|it's|they|them|their|theirs|this|that|these|those|he|him|his|she|her|hers|former|latter|above|previous|same|such)\b/i,
];
const SHORT_QUESTION_WORDS = 3;

export function needsRewrite(question, chatHistory = []) {
    if (!Array.isArray(chatHistory) || chatHistory.length === 0) return false;

    const text = String(question ?? '').trim();
    if (!text) return false;
    if (isConversational(text)) return false;
    if (FOLLOW_UP_PATTERNS.some((pattern) => pattern.test(text))) return true;

    return text.split(/\s+/).filter(Boolean).length <= SHORT_QUESTION_WORDS;
}

export { formatScoreRange };

function parseToolResult(raw) {
    try { return JSON.parse(raw) ?? {}; } catch { return {}; }
}

/**
 * Whether a tool result contains document evidence the answer can rely on.
 * Every evidence-producing tool must be listed here, otherwise answers built
 * from it are replaced with the fallback message.
 */
export function toolFoundContext(name, parsed) {
    if (!parsed || parsed.error) return false;
    switch (name) {
        case 'search_documents': return (parsed.count ?? 0) > 0;
        case 'get_page_content': return (parsed.chunks ?? 0) > 0;
        case 'extract_tables': return Boolean(parsed.content);
        case 'query_graph': return (parsed.records?.length ?? 0) > 0;
        case 'get_related_entities': return (parsed.relations?.length ?? 0) > 0 || Boolean(parsed.context);
        case 'compare_documents': return (parsed.sharedEntities?.length ?? 0) > 0;
        case 'explore_relationship': return (parsed.connections || []).some((c) => c.found)
            || Object.values(parsed.directRelations || {}).some((l) => l.length > 0)
            || Boolean(parsed.context);
        default: return false;
    }
}

const REFUSAL_PATTERN = /don't have enough|do not have enough|not enough (information|context)|insufficient (information|context)|could not find|couldn't find|unable to find|unable to answer|cannot answer|not able to (find|answer)|no (relevant|supporting) (information|context|passages)|does not (contain|mention|provide)|doesn't (contain|mention|provide)/i;

/**
 * A blanket refusal says the information is missing without citing any
 * evidence. A partial answer ("X is 5 [Page 2]; the date is not mentioned")
 * is a legitimate result and must not be discarded.
 */
export function isBlanketRefusal(text) {
    const t = String(text ?? '').trim();
    if (!t) return false;
    if (!REFUSAL_PATTERN.test(t)) return false;
    return !/\[Page\s*\d/i.test(t);
}

function conversationalReply(question) {
    const text = String(question ?? '').trim().toLowerCase();
    if (/^(hi|hello|hey)\b/.test(text)) return "Hello! How can I help you today?";
    if (/^(thanks|thank you|thx|ty|cheers|appreciate)\b/.test(text)) return "You're welcome! Let me know if you have any other questions about the document.";
    if (/^(bye|goodbye)\b/.test(text)) return "Goodbye! Feel free to come back anytime.";
    return "You're welcome! Let me know if you have any other questions about the document.";
}

function isConversational(question) {
    const CONVERSATIONAL_PATTERNS = [
        /^(hi|hello|hey|thanks|thank you|thx|ty|great|awesome|perfect|helpful|got it|ok|okay|sure|bye|goodbye|cool|nice|appreciate|cheers)\b/i,
        /^(that'?s? (it|all|great|helpful|perfect|awesome)|you'?re (welcome|helpful)|no (problem|worries))\b/i,
    ];
    const text = String(question ?? '').trim();
    if (!text) return false;
    if (text.split(/\s+/).filter(Boolean).length <= 4 && CONVERSATIONAL_PATTERNS.some((p) => p.test(text))) {
        return true;
    }
    return false;
}

export function createChatSession({
    vectorStore,
    model,
    rewriteModel = model,
    scoreThreshold = DEFAULT_SCORE_THRESHOLD,
    topK = DEFAULT_TOP_K,
    maxHistoryMessages = DEFAULT_MAX_HISTORY_MESSAGES,
    retry = {},
    streaming = false,
    onToken = (token) => process.stdout.write(token),
    agentic = false,
    maxAgentSteps = (Number.isInteger(Number(process.env.AGENTIC_MAX_STEPS)) && Number(process.env.AGENTIC_MAX_STEPS) >= 1)
        ? Number(process.env.AGENTIC_MAX_STEPS)
        : 8,
    indexName = null,
    documentFilter = null,
    documents = null,
    chunkStore = null,
} = {}) {
    if (!vectorStore || typeof vectorStore.similaritySearchWithScore !== 'function') {
        throw new Error('createChatSession requires a vectorStore');
    }
    if (!model) {
        throw new Error('createChatSession requires a chat model');
    }
    if (!rewriteModel) {
        throw new Error('createChatSession requires a rewrite model');
    }
    if (typeof onToken !== 'function') {
        throw new Error('onToken must be a function');
    }
    if (!Number.isFinite(scoreThreshold) || scoreThreshold < -1 || scoreThreshold > 1) {
        throw new Error('scoreThreshold must be a number between -1 and 1');
    }
    if (!Number.isInteger(topK) || topK < 1) {
        throw new Error('topK must be a positive integer');
    }
    if (!Number.isInteger(maxHistoryMessages) || maxHistoryMessages < 0) {
        throw new Error('maxHistoryMessages must be a non-negative integer');
    }
    if (agentic && (!Number.isInteger(maxAgentSteps) || maxAgentSteps < 1)) {
        throw new Error('maxAgentSteps must be a positive integer');
    }

    const retryOptions = {
        maxAttempts: DEFAULT_MAX_ATTEMPTS,
        baseDelayMs: DEFAULT_RETRY_BASE_DELAY_MS,
        ...retry,
    };

    const rewriteChain = rewritePrompt.pipe(rewriteModel).pipe(new StringOutputParser());
    const chain = answerPrompt.pipe(model).pipe(new StringOutputParser());

    const docs = documents || [];
    const scopeOptions = { documentFilter, documents: docs, chunkStore };
    const searchTool = agentic
        ? createSearchTool(vectorStore, { scoreThreshold, defaultTopK: topK, ...scopeOptions })
        : null;
    const pageTool = createPageContentTool(vectorStore, scopeOptions);
    const agentTools = [];
    if (searchTool) agentTools.push(searchTool);
    agentTools.push(pageTool);
    agentTools.push(createExtractTablesTool(vectorStore, scopeOptions));
    agentTools.push(createCalculatorTool());
    if (agentic) {
        agentTools.push(createDocumentListTool(docs));
    }
    if (agentic && indexName && graph.getDriver()) {
        agentTools.push(createGraphTool(indexName, { documents: docs }));
        agentTools.push(createCompareDocumentsTool(indexName, { documents: docs }));
        agentTools.push(createRelatedEntitiesTool(indexName, { documents: docs }));
        agentTools.push(createExploreRelationshipTool(indexName, { documents: docs }));
    }
    const toolByName = Object.fromEntries(agentTools.map((t) => [t.name, t]));
    const agentModel = agentic && agentTools.length ? model.bindTools(agentTools) : null;
    const chatHistory = [];

    function pruneHistory() {
        if (chatHistory.length > maxHistoryMessages) {
            chatHistory.splice(0, chatHistory.length - maxHistoryMessages);
        }
    }

    // Page shortcuts only make sense when one document is in scope; otherwise
    // "page 4" is ambiguous and pages from different files would be mixed.
    function singleDocumentScope() {
        return docs.length <= 1;
    }

    // Load prior turns (e.g. from the client), keeping only the most recent
    // messages so prompts stay bounded.
    function loadHistory(messages = []) {
        for (const m of messages) {
            if (m instanceof HumanMessage || m instanceof AIMessage) chatHistory.push(m);
        }
        pruneHistory();
    }

    // A failing tool must not abort the whole answer: report the error back to
    // the model so it can try different arguments or another tool.
    async function runTool(tc) {
        const t = toolByName[tc.name];
        if (!t) {
            return JSON.stringify({ error: `Unknown tool "${tc.name}". Available tools: ${Object.keys(toolByName).join(', ')}` });
        }
        try {
            const raw = await t.invoke(tc.args ?? {});
            return typeof raw === 'string' ? raw : JSON.stringify(raw);
        } catch (err) {
            console.warn(`  ${tc.name} failed: ${errorMessage(err)}`);
            return JSON.stringify({
                error: `${tc.name} failed: ${errorMessage(err)}. Try different arguments or another tool.`,
            });
        }
    }

    async function agenticChat(question) {
        if (isConversational(question)) {
            const convPrompt = "You are a friendly assistant. Respond naturally and concisely (1-3 sentences). Do not search any documents. If the user asks a factual question about a document, gently point them to ask it directly.";
            const msgs = [new SystemMessage(convPrompt), ...chatHistory, new HumanMessage(question)];
            const result = await withRetry(() => model.invoke(msgs), { label: 'Conversational reply', ...retryOptions });
            const reply = result.ok ? toText(result.value.content) : conversationalReply(question);
            const finalReply = reply.trim() ? reply : conversationalReply(question);
            chatHistory.push(new HumanMessage(question), new AIMessage(finalReply));
            pruneHistory();
            if (streaming) {
                onToken(finalReply);
                onToken('\n');
            } else {
                console.log(`\n${finalReply}\n`);
            }
            return;
        }

        // Shortcut only for simple, single-page questions ("summarize page 4").
        // Anything comparative or multi-part goes through normal retrieval.
        const pageNum = parsePageNumber(question);
        if (pageNum && isSimplePageQuestion(question) && singleDocumentScope()) {
            try {
                const raw = await pageTool.invoke({ page: pageNum });
                let parsed = {};
                try { parsed = JSON.parse(raw); } catch { parsed = {}; }
                if ((parsed.chunks ?? 0) > 0) {
                    const ctx = parsed.content;
                    const messages = [
                        new SystemMessage('You are a helpful assistant. Answer using only the provided page content. Cite the page number. If the content does not contain the answer, say you do not have enough information to answer that question.'),
                        ...chatHistory.slice(-6),
                        new HumanMessage(`Context from page ${pageNum}:\n\n${ctx}\n\nQuestion: ${question}`),
                    ];
                    const result = await withRetry(() => model.invoke(messages), { label: 'Answering from page', ...retryOptions });
                    const answer = result.ok ? toText(result.value.content) : FALLBACK_ANSWER;
                    const finalAnswer = answer.trim() ? answer : FALLBACK_ANSWER;
                    chatHistory.push(new HumanMessage(question), new AIMessage(finalAnswer));
                    pruneHistory();
                    if (streaming) {
                        onToken(finalAnswer);
                        onToken('\n');
                    } else {
                        console.log(`\n${finalAnswer}\n`);
                    }
                    return;
                }
            } catch (e) {
                console.warn('Page pre-fetch failed:', e.message);
            }
        }

        const docList = docs.length
            ? docs.map((d) => {
                const parts = [];
                if (d.pageCount) parts.push(`${d.pageCount} pages`);
                if (d.graphState) parts.push(`knowledge graph: ${GRAPH_STATE_LABELS[d.graphState] || d.graphState}`);
                return `- ${d.name}${parts.length ? ` (${parts.join(', ')})` : ''}`;
            }).join('\n')
            : '(no documents indexed yet — tell the user to upload a PDF first)';

        const graphAvailable = Boolean(toolByName.query_graph);
        const graphSection = graphAvailable
            ? `\nA knowledge graph of entities and relations extracted from the documents is available ` +
              `(explore_relationship, query_graph, get_related_entities, compare_documents). Use it to discover how ` +
              `things connect, then confirm facts and page numbers in the source passages.\n`
            : '';
        const relationshipSteps = graphAvailable
            ? `   1. List every entity in the question, including implied ones ("its promoter", "the rating agency").
   2. Call explore_relationship with all of them in one call. It resolves abbreviations/aliases and returns connecting chains, each entity's direct relations, and source passages.
   3. Treat graph hops as leads, not proof: confirm each hop you use in the returned passages; if a hop has no passage, verify it with search_documents ("<A> <B>") or get_page_content on its page.
   4. Fill gaps: for pairs with no connection, search each pair explicitly, and explore intermediate entities that appear in the direct relations (query_graph "neighbors" with hops 2-3, or "path").
   5. Look for every kind of link the question allows: ownership/stakes, parent/subsidiary, promoter, lender/borrower, rating/rated-by, regulator, contracts, people and roles, causes/effects, dependencies, time order.
   6. Documents whose knowledge graph is not ready are only reachable through search: for them, search each entity and each pair of entities, and read the pages where two of them appear together.
   7. Across documents, the same entity is one graph node, so chains can span several PDFs; cite the document for every hop.`
            : `   1. List every entity in the question, including implied ones.
   2. Search for each entity's relationships separately, then search each pair together ("<A> <B>").
   3. Read the full pages of passages that mention two of the entities; follow references to other pages.
   4. Look for intermediate entities that connect them and search those too.`;

        const AGENTIC_SYSTEM_PROMPT = `You are an expert research assistant answering questions about the provided documentation.

Available documents:
${docList}
${graphSection}
You have tools to gather evidence. You MUST use tools before answering any factual question. Follow this playbook.

A. Understand the question
   - Identify every sub-question, condition, entity, date, number, and comparison in the user's question.
   - For relational/complex questions, list the pieces of evidence you will need before searching.

B. Retrieval strategy
   - Decompose complex or multi-part questions into focused, standalone sub-queries; search each separately.
   - Parallelize independent sub-queries.
   - Choose topK per sub-query: 4-6 for a single fact; 8-12 for broader coverage or aggregation; up to 20 only when reading a whole page/section.
   - Cross-document: list_documents first, then search per document (pass "document").
   - Specific page: get_page_content. Page numbers are the PDF's page order (1 = first page of the file); printed page labels may differ.
   - Tables/slabs/rates/thresholds: extract_tables on that page, then map each value to its row and column header.
   - Arithmetic (interest, EMI, growth, percentages, totals, differences): calculate. Never do mental math.
   - Relationships/traversal/prerequisites/dependencies/how things connect: follow section R below.
   - Cross-document overlap/common concepts: compare_documents (if available), plus search_documents per document.
   - If a passage references another page/section/table ("see page X", "as per section Y", "refer table Z"), fetch that target too.

R. Relationship questions (how is X related to Y, chains of ownership/control/dependency, who/what connects them, indirect effects, "everything linked to X")
${relationshipSteps}
   Then: answer with the chain hop by hop, e.g. "A —owns 37.1% of→ B [Page 3] —whose debt is rated by→ C [Page 1]". Say which links are stated explicitly and which you inferred by combining facts, and state plainly if no connection is supported by the documents.

C. Iterate before concluding
   - Do not declare "not enough information" until you have run at least 3 varied searches with different phrasing and fetched full pages of promising results.
   - After each round, check which sub-questions remain unanswered; run targeted follow-up searches for those only.
   - If snippets are fragmented, use get_page_content to read the full page.
   - On empty/error results, try an alternative query or tool, or state the specific limitation.

D. Synthesize
   - Answer only from retrieved context.
   - Address EVERY sub-part of the original question. If a part is truly absent, say exactly which part is missing — never a blanket "I don't have enough information" when some parts were found.
   - Cite [Page N] for every factual claim; for multi-document, also cite the filename.
   - Never fabricate facts, values, or page numbers.
   - Rules vs outcomes: a will clause, contract term, policy or condition says what should happen, not what did happen. If the documents never state the outcome (who actually received, approved or did something), say that the outcome is not stated, and present any deduction separately, labelled as your inference.
   - Criteria: when applying a criterion ("eldest grandson", "aged 25 by 1 September", "acknowledged in writing"), check every candidate against every part of it (including gender, dates and relationship type) and exclude those that do not qualify.
   - Kinship: to relate two people, trace each one up to their nearest common ancestor, separately along legal parentage (birth certificate, marriage, adoption, written acknowledgment) and along biological parentage, then name each relationship precisely (half-, step-, adoptive, -in-law, "first cousin once removed"). Having different fathers does not make two people legally unrelated if they share other ancestors.
   - Stay on the question: include only the steps and facts that answer it; do not append related but separate events.
   - Be concise and clear. Preserve numbers, dates, units exactly.

Rules
   - Never call the same tool with the same arguments twice.
   - Prefer parallel calls for independent work.
   - No tools for greetings/meta/small-talk.
   - Self-check: every sub-part of the question is addressed before giving up.
   - If a search is partial, retry with broader/different wording or fetch the full page.
   - On tool errors/empty results, try an alternative or state the limitation.
   - Once sufficient, stop calling tools and answer.`;

        const messages = [
            new SystemMessage({ content: [{ type: 'text', text: AGENTIC_SYSTEM_PROMPT, cache_control: { type: 'ephemeral' } }] }),
            ...chatHistory.slice(-6),
            new HumanMessage(question),
        ];

        const isGreeting = isConversational(question);
        // Force a tool call on the first step where the model supports it.
        // Some models reject tool_choice "required"; for those, fall back to
        // automatic tool choice (and remember it) instead of failing.
        const modelKey = String(model?.model ?? model?.modelName ?? '');
        const forcedToolChoiceSupported = !NO_FORCED_TOOL_CHOICE.has(modelKey);
        const boundModel = isGreeting || !forcedToolChoiceSupported
            ? agentModel
            : model.bindTools(agentTools, { tool_choice: 'required' });
        let nudgedToUseTools = false;

        let finalAnswer = null;
        let hasContext = false;
        let hasCalculation = false;
        let searched = false;
        let forcedRetries = 0;
        let steps = 0;

        while (steps < maxAgentSteps) {
            steps++;
            const modelToUse = (steps === 1 && !isGreeting) ? boundModel : agentModel;
            let result = await withRetry(
                () => modelToUse.invoke(messages),
                { label: `Agent step ${steps}`, ...retryOptions }
            );
            if (!result.ok && modelToUse !== agentModel && /tool_choice/i.test(errorDetails(result))) {
                console.log(`Model "${modelKey}" does not support forced tool calls; using automatic tool choice.`);
                NO_FORCED_TOOL_CHOICE.add(modelKey);
                result = await withRetry(
                    () => agentModel.invoke(messages),
                    { label: `Agent step ${steps}`, ...retryOptions }
                );
            }
            if (!result.ok) {
                throw new Error(`Agent model call failed: ${result.message}`);
            }

            const ai = result.value;
            messages.push(ai);

            const toolCalls = ai.tool_calls ?? [];
            if (toolCalls.length === 0 && !searched && !nudgedToUseTools && !isGreeting && steps < maxAgentSteps) {
                // Without forced tool choice a model may answer from memory.
                // Ask once for evidence before accepting an answer.
                nudgedToUseTools = true;
                messages.push(new HumanMessage(
                    'Do not answer from memory. Use the tools to find the evidence in the documents first, then answer with citations.'
                ));
                continue;
            }
            if (toolCalls.length === 0) {
                const candidate = toText(ai.content);
                // One extra retrieval round for a blanket refusal. Partial answers
                // that cite evidence are accepted as they are.
                if (isBlanketRefusal(candidate) && searched && forcedRetries < 1 && steps < maxAgentSteps) {
                    forcedRetries++;
                    console.log('Answer is a blanket refusal; trying one more retrieval round...');
                    messages.push(new HumanMessage(
                        'Before concluding that the information is missing, try up to 2 more searches with different ' +
                        'wording (synonyms, and the exact terms the document is likely to use), and read the full page ' +
                        'of any promising result with get_page_content. Do not repeat earlier queries. If it is still ' +
                        'not found, say precisely which part of the question the documents do not cover.'
                    ));
                    continue;
                }
                finalAnswer = candidate.trim() ? candidate : null;
                break;
            }

            searched = true;
            console.log(`Step ${steps}: running ${toolCalls.length} tool call(s)...`);
            const toolMessages = await Promise.all(toolCalls.map(async (tc) => {
                const args = tc.args ?? {};
                const raw = await runTool(tc);
                const parsed = parseToolResult(raw);
                if (toolFoundContext(tc.name, parsed)) hasContext = true;
                if (tc.name === 'calculate' && parsed.result != null) hasCalculation = true;
                if (parsed.error) {
                    console.log(`  ${tc.name} → error: ${parsed.error}`);
                } else if (tc.name === 'search_documents') {
                    console.log(`  search "${args.query}" → ${parsed.count ?? 0} chunks`);
                } else if (tc.name === 'get_page_content') {
                    console.log(`  page ${args.page} → ${parsed.chunks ?? 0} chunks`);
                } else if (tc.name === 'calculate') {
                    console.log(`  calculate "${args.expression}" → ${parsed.result}`);
                } else {
                    console.log(`  ${tc.name} → ${parsed.count ?? parsed.records?.length ?? 'done'}`);
                }
                return new ToolMessage({ tool_call_id: tc.id, name: tc.name, content: raw });
            }));
            messages.push(...toolMessages);
        }

        if (finalAnswer === null) {
            // Safety net: if no context was gathered, try the original question directly.
            if (!hasContext && searchTool) {
                console.log('No context gathered; retrying with the original question...');
                const raw = await runTool({ name: searchTool.name, args: { query: question, topK } });
                const parsed = parseToolResult(raw);
                if ((parsed.count ?? 0) > 0) {
                    hasContext = true;
                    messages.push(new HumanMessage(`Retrieved context (fallback search):\n${parsed.context}`));
                }
            }
            for (let attempt = 0; attempt < 2 && (!finalAnswer || !finalAnswer.trim()); attempt++) {
                if (attempt > 0) console.log('Empty response; retrying final answer...');
                const finalizer = model.bindTools([]);
                const finalMessages = [
                    ...messages,
                    new HumanMessage(
                        'Stop calling tools and answer the original question now, using only the tool results above. ' +
                        'Address every sub-part of the question. Cite [Page N] (and the document name when there are ' +
                        'several documents) for every factual claim, including names, dates and figures. Use only ' +
                        'numbers that appear in the results or were computed by the calculate tool. If the results do ' +
                        'not answer a sub-part, say clearly which part the documents do not cover. Do not guess and do ' +
                        'not use outside knowledge.'
                    ),
                ];
                const last = await withRetry(
                    () => finalizer.invoke(finalMessages),
                    { label: 'Finalizing answer', ...retryOptions }
                );
                if (last.ok) finalAnswer = toText(last.value.content);
            }
            if (!finalAnswer || !finalAnswer.trim()) finalAnswer = FALLBACK_ANSWER;
        }

        if (searched && !hasContext && !hasCalculation && finalAnswer && !finalAnswer.toLowerCase().includes("don't have enough")) {
            finalAnswer = FALLBACK_ANSWER;
        }
        if (!finalAnswer || !finalAnswer.trim()) finalAnswer = FALLBACK_ANSWER;

        chatHistory.push(new HumanMessage(question), new AIMessage(finalAnswer));
        pruneHistory();

        if (streaming) {
            onToken(finalAnswer);
            onToken('\n');
        } else {
            console.log(`\n${finalAnswer}\n`);
        }
    }

    async function rewriteQuestion(question) {
        if (!needsRewrite(question, chatHistory)) return question;

        console.log('Rewriting follow-up question using conversation history...');
        const result = await withRetry(
            () => rewriteChain.invoke({ chat_history: chatHistory, question }),
            { label: 'Rewriting follow-up question', ...retryOptions }
        );

        if (!result.ok) {
            console.warn(`Could not rewrite follow-up question, using it as-is: ${result.message}`);
            return question;
        }

        const standalone = String(result.value ?? '').trim();
        return standalone || question;
    }

    async function chatting(question) {
        if (agentic) {
            await agenticChat(question);
            return;
        }

        if (isConversational(question)) {
            const convPrompt = "You are a friendly assistant. Respond naturally and concisely (1-3 sentences). Do not search any documents. If the user asks a factual question about a document, gently point them to ask it directly.";
            const msgs = [new SystemMessage(convPrompt), ...chatHistory, new HumanMessage(question)];
            const result = await withRetry(() => model.invoke(msgs), { label: 'Conversational reply', ...retryOptions });
            const reply = result.ok ? toText(result.value.content) : conversationalReply(question);
            const finalReply = reply.trim() ? reply : conversationalReply(question);
            chatHistory.push(new HumanMessage(question), new AIMessage(finalReply));
            pruneHistory();
            if (streaming) {
                onToken(finalReply);
                onToken('\n');
            } else {
                console.log(`\n${finalReply}\n`);
            }
            return;
        }

        // Shortcut only for simple, single-page questions ("summarize page 4").
        // Anything comparative or multi-part goes through normal retrieval.
        const pageNum = parsePageNumber(question);
        if (pageNum && isSimplePageQuestion(question) && singleDocumentScope()) {
            try {
                const raw = await pageTool.invoke({ page: pageNum });
                let parsed = {};
                try { parsed = JSON.parse(raw); } catch { parsed = {}; }
                if ((parsed.chunks ?? 0) > 0) {
                    const ctx = parsed.content;
                    console.log(`Using full content of page ${pageNum}.`);
                    const context = ctx;
                    console.log('Generating answer...');
                    const payload = { context, question, chat_history: chatHistory.slice(-6) };
                    let answerResult;
                    if (streaming) {
                        let wroteChunk = false;
                        answerResult = await withRetry(async () => {
                            wroteChunk = false;
                            let answer = '';

                            try {
                                const stream = await chain.stream(payload);
                                for await (const chunk of stream) {
                                    if (!chunk) continue;
                                    wroteChunk = true;
                                    answer += chunk;
                                    onToken(chunk);
                                }
                            } catch (err) {
                                if (wroteChunk) {
                                    onToken('\n');
                                    const wrapped = new Error(errorMessage(err));
                                    wrapped.retryable = false;
                                    throw wrapped;
                                }
                                throw err;
                            }

                            return answer;
                        }, { label: 'Generating answer', ...retryOptions });
                    } else {
                        answerResult = await withRetry(
                            () => chain.invoke(payload),
                            { label: 'Generating answer', ...retryOptions }
                        );
                    }
                    if (!answerResult.ok) {
                        throw new Error(`Answer generation failed: ${answerResult.message}`);
                    }
                    const answer = answerResult.value || FALLBACK_ANSWER;
                    const finalAnswer = answer.trim() ? answer : FALLBACK_ANSWER;
                    chatHistory.push(new HumanMessage(question), new AIMessage(finalAnswer));
                    pruneHistory();
                    if (streaming) {
                        if (finalAnswer === FALLBACK_ANSWER && !answer.trim()) {
                            onToken(FALLBACK_ANSWER);
                        }
                        onToken('\n');
                    } else {
                        console.log(`\n${finalAnswer}\n`);
                    }
                    return;
                }
            } catch (e) {
                console.warn('Page pre-fetch failed:', e.message);
            }
        }

        const searchQuery = await rewriteQuestion(question);
        if (searchQuery !== question) {
            console.log(`Standalone search query: "${searchQuery}"`);
        }

        const recentHistory = chatHistory.slice(-6);

        console.log(`Embedding the query and searching Pinecone for the top ${topK} matching chunks...`);
        const searchResult = await withRetry(
            () => vectorStore.similaritySearchWithScore(searchQuery, topK, documentFilter || undefined),
            { label: 'Searching Pinecone', ...retryOptions }
        );

        if (!searchResult.ok) {
            throw new Error(`Pinecone search failed: ${searchResult.message}`);
        }

        const results = searchResult.value ?? [];
        const retrievedDocs = results
            .filter(([, score]) => score >= scoreThreshold)
            .map(([doc]) => doc);

        const pages = [...new Set(retrievedDocs.map(pageRange).filter(Boolean))];
        const scoreRange = formatScoreRange(results.map(([, score]) => score));
        console.log(
            `Retrieved ${results.length} chunks; kept ${retrievedDocs.length} above the ${scoreThreshold} relevance threshold` +
            `${scoreRange ? ` (scores ${scoreRange})` : ''}` +
            `${pages.length ? ` (page(s): ${pages.join(', ')})` : ''}`
        );

        if (retrievedDocs.length === 0) {
            console.log(`${FALLBACK_ANSWER}\n`);
            chatHistory.push(new HumanMessage(question), new AIMessage(FALLBACK_ANSWER));
            pruneHistory();
            return;
        }

        const context = retrievedDocs
            .map((doc) => {
                const source = docs.length > 1
                    ? ` | ${docs.find((d) => String(d.documentId) === String(doc.metadata?.documentId))?.name ?? doc.metadata?.source ?? 'doc'}`
                    : '';
                return `[Page ${pageRange(doc) ?? 'unknown'}${source}]\n${doc.pageContent}`;
            })
            .join('\n\n---\n\n');

        console.log('Generating answer...');
        const payload = { context, question, chat_history: recentHistory };
        let answerResult;

        if (streaming) {
            let wroteChunk = false;
            answerResult = await withRetry(async () => {
                wroteChunk = false;
                let answer = '';

                try {
                    const stream = await chain.stream(payload);
                    for await (const chunk of stream) {
                        if (!chunk) continue;
                        wroteChunk = true;
                        answer += chunk;
                        onToken(chunk);
                    }
                } catch (err) {
                    if (wroteChunk) {
                        onToken('\n');
                        const wrapped = new Error(errorMessage(err));
                        wrapped.retryable = false;
                        throw wrapped;
                    }
                    throw err;
                }

                return answer;
            }, { label: 'Generating answer', ...retryOptions });
        } else {
            answerResult = await withRetry(
                () => chain.invoke(payload),
                { label: 'Generating answer', ...retryOptions }
            );
        }

        if (!answerResult.ok) {
            throw new Error(`Answer generation failed: ${answerResult.message}`);
        }

        const answer = answerResult.value || FALLBACK_ANSWER;
        const finalAnswer = answer.trim() ? answer : FALLBACK_ANSWER;
        chatHistory.push(new HumanMessage(question), new AIMessage(finalAnswer));
        pruneHistory();

        if (streaming) {
            if (finalAnswer === FALLBACK_ANSWER && !answer.trim()) {
                onToken(FALLBACK_ANSWER);
            }
            onToken('\n');
        } else {
            console.log(`\n${finalAnswer}\n`);
        }
    }

    return { chatting, chatHistory, rewriteQuestion, loadHistory };
}