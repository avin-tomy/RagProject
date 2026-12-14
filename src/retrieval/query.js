import { HumanMessage, AIMessage, SystemMessage, ToolMessage } from '@langchain/core/messages';
import {
    DEFAULT_SCORE_THRESHOLD,
    DEFAULT_TOP_K,
    DEFAULT_MAX_HISTORY_MESSAGES,
    AGENT_MAX_STEPS,
} from '../config.js';
import { withRetry, errorMessage, DEFAULT_MAX_ATTEMPTS, DEFAULT_RETRY_BASE_DELAY_MS } from '../utils/retry.js';
import {
    createSearchTool,
    createGraphTool,
    createDocumentListTool,
    createCompareDocumentsTool,
    createPageContentTool,
    createExtractTablesTool,
    createCalculatorTool,
    createRelatedEntitiesTool,
    createExploreRelationshipTool,
} from './tools.js';
import * as graph from '../graph/graph.js';
import { parsePageNumber, isSimplePageQuestion } from '../utils/pageQuestion.js';
import { logger } from '../utils/logger.js';

export const FALLBACK_ANSWER = "I don't have enough information to answer that question.";

// Recent turns included in the model's prompt.
const PROMPT_HISTORY = 6;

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

function toText(content) {
    if (typeof content === 'string') return content;
    if (Array.isArray(content)) {
        return content.map((c) => (typeof c === 'string' ? c : (c?.text ?? c?.content ?? ''))).join('');
    }
    if (content && typeof content === 'object') return content.text ?? content.content ?? String(content);
    return String(content ?? '');
}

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
    if (!t || !REFUSAL_PATTERN.test(t)) return false;
    return !/\[Page\s*\d/i.test(t);
}

const SMALL_TALK = /^(?:hi|hello|hey|thanks|thank you|thx|ty|great|awesome|perfect|helpful|got it|ok|okay|sure|bye|goodbye|cool|nice|appreciate(?: it)?|cheers|that'?s? (?:it|all|great|helpful|perfect|awesome)|you'?re (?:welcome|helpful)|no (?:problem|worries))\b[\s!.,]*/i;
const SMALL_TALK_TAIL = /^(?:(?:there|again|so much|a lot|very much|everyone|all|for (?:that|this|the help|your help)|you|mate|work|job|how are you(?: doing)?)\b[\s!.,?]*)*$/i;

/**
 * Greetings and thanks with nothing else in them. "Hi, what is EBITDA?" or
 * "ok so what was the revenue" are questions and must go to retrieval.
 */
export function isConversational(question) {
    let text = String(question ?? '').trim();
    if (!text || text.split(/\s+/).length > 6) return false;
    let matched = false;
    for (let m = SMALL_TALK.exec(text); m && m[0]; m = SMALL_TALK.exec(text)) {
        matched = true;
        text = text.slice(m[0].length);
    }
    return matched && SMALL_TALK_TAIL.test(text);
}

// Small talk is answered without a model call: it is instant and free.
function cannedReply(question) {
    const text = String(question ?? '').trim().toLowerCase();
    if (/^(hi|hello|hey)\b/.test(text)) return 'Hello! How can I help you today?';
    if (/^(bye|goodbye)\b/.test(text)) return 'Goodbye! Feel free to come back anytime.';
    return "You're welcome! Let me know if you have any other questions about the document.";
}

function systemPrompt(documents, graphAvailable) {
    const docList = documents.length
        ? documents.map((d) => {
            const parts = [];
            if (d.pageCount) parts.push(`${d.pageCount} pages`);
            if (d.graphState) parts.push(`knowledge graph: ${GRAPH_STATE_LABELS[d.graphState] || d.graphState}`);
            return `- ${d.name}${parts.length ? ` (${parts.join(', ')})` : ''}`;
        }).join('\n')
        : '(no documents indexed yet — tell the user to upload a PDF first)';

    const graphSection = graphAvailable
        ? '\nA knowledge graph of entities and relations extracted from the documents is available ' +
          '(explore_relationship, query_graph, get_related_entities, compare_documents). Use it to discover how ' +
          'things connect, then confirm facts and page numbers in the source passages.\n'
        : '';

    const relationshipSteps = graphAvailable
        ? `   1. List every entity in the question, including implied ones ("her employer", "the parent company").
   2. Call explore_relationship with all of them in one call. It resolves abbreviations, aliases and first names, and returns for each pair: the family relationship computed from parent links ("kinship", with both lines of descent), connecting chains, each entity's direct relations, and source passages.
   3. Graph labels are normalised: PARENT_OF always points from parent to child, ADOPTED from adoptive parent to child; SPOUSE_OF and SIBLING_OF have no direction. Dates and details (shares, amounts, "divorced 2001") are shown in brackets on each hop.
   4. Treat graph hops as leads, not proof: confirm each hop you use in the returned passages; if a hop has no passage, verify it with search_documents ("<A> <B>") or get_page_content on its page. For kinship, confirm every parent link in the lines of descent.
   5. Fill gaps: for pairs with no connection, search each pair explicitly, and explore intermediate entities that appear in the direct relations (query_graph "neighbors" with hops 2-3, or "path").
   6. "Who are all the ...", "how many ..." questions (all grandchildren, every shareholder): collect candidates with query_graph "neighbors" (with relationType and hops) or list_entities, then check each one in the text, and list them exhaustively.
   7. Look for every kind of link the question allows: family and personal ties, roles and employment, ownership and control, membership, contracts and transactions, inheritance, causes and effects, dependencies, time order.
   8. Documents whose knowledge graph is not ready are only reachable through search: for them, search each entity and each pair of entities, and read the pages where two of them appear together.
   9. Across documents, the same entity is one graph node, so chains can span several PDFs; cite the document for every hop.`
        : `   1. List every entity in the question, including implied ones.
   2. Search for each entity's relationships separately, then search each pair together ("<A> <B>").
   3. Read the full pages of passages that mention two of the entities; follow references to other pages.
   4. Look for intermediate entities that connect them and search those too.`;

    return `You are an expert research assistant answering questions about the provided documentation.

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
   - Tables, schedules, lists of figures: extract_tables on that page, then map each value to its row and column header.
   - Arithmetic (totals, differences, percentages, ages, durations, growth, interest): calculate. Never do mental math.
   - Relationships/traversal/prerequisites/dependencies/how things connect: follow section R below.
   - Cross-document overlap/common concepts: compare_documents (if available), plus search_documents per document.
   - If a passage references another page/section/table ("see page X", "as per section Y", "refer table Z"), fetch that target too.

R. Relationship questions (how is X related to Y, chains of ownership/control/dependency, who/what connects them, indirect effects, "everything linked to X")
${relationshipSteps}
   Then: answer with the chain hop by hop, e.g. "A —parent of→ B [Page 3] —employed by→ C [Page 7]". Say which links are stated explicitly and which you inferred by combining facts, and state plainly if no connection is supported by the documents.

C. Iterate before concluding
   - Do not declare "not enough information" until you have run at least 3 varied searches with different phrasing and fetched full pages of promising results.
   - After each round, check which sub-questions remain unanswered; run targeted follow-up searches for those only.
   - If snippets are fragmented, use get_page_content to read the full page.
   - On empty/error results, try an alternative query or tool, or state the specific limitation.

D. Synthesize
   - Start with a direct answer to the question in one or two sentences, then give the supporting steps or chain.
   - Answer only from retrieved context.
   - Address EVERY sub-part of the original question. If a part is truly absent, say exactly which part is missing — never a blanket "I don't have enough information" when some parts were found.
   - Cite [Page N] for every factual claim; for multi-document, also cite the filename.
   - Never fabricate facts, values, or page numbers.
   - Rules vs outcomes: a clause, term, policy or condition says what should happen, not what did happen. If the documents never state the outcome, say that it is not stated, and present any deduction separately, labelled as your inference.
   - Conditions: when the question applies a condition (an age or date cutoff, a role, a qualification, a type of relationship), check every candidate against every part of it and exclude those that fail any part.
   - Family relationships: name them precisely (half-, step-, adoptive, -in-law, "first cousin once removed"). explore_relationship's "familyRelationships" are computed exactly from the parent links: use those names and cite the parent links in each line of descent. When it lists a legal and a biological relationship, give both. Never say two people are unrelated when a family relationship was computed, and do not replace it with a looser word the text uses ("cousin").
   - Stay on the question: include only the steps and facts that answer it; do not append related but separate events.
   - When tracing events or a chain over time, list the steps in date order.
   - Write only the answer: no narration of your process ("Now I have the evidence...", "Let me trace...").
   - Be concise and clear. Preserve numbers, dates, units exactly.

Rules
   - Never call the same tool with the same arguments twice.
   - Prefer parallel calls for independent work.
   - No tools for greetings/meta/small-talk.
   - Self-check: every sub-part of the question is addressed before giving up.
   - Once sufficient, stop calling tools and answer.`;
}

/**
 * A question-answering session over a user's documents. The agent decides
 * which tools to call (search, page reads, tables, calculator, graph) and
 * answers from what they return.
 *
 * @returns {{ ask: (question: string) => Promise<string>, loadHistory: (messages: Array) => void, chatHistory: Array }}
 */
export function createChatSession({
    vectorStore,
    model,
    scoreThreshold = DEFAULT_SCORE_THRESHOLD,
    topK = DEFAULT_TOP_K,
    maxHistoryMessages = DEFAULT_MAX_HISTORY_MESSAGES,
    retry = {},
    maxAgentSteps = AGENT_MAX_STEPS,
    tenantKey = null,
    documentFilter = null,
    documents = null,
    chunkStore = null,
} = {}) {
    if (!vectorStore || typeof vectorStore.similaritySearchWithScore !== 'function') {
        throw new Error('createChatSession requires a vectorStore');
    }
    if (!model) throw new Error('createChatSession requires a chat model');
    if (!Number.isFinite(scoreThreshold) || scoreThreshold < -1 || scoreThreshold > 1) {
        throw new Error('scoreThreshold must be a number between -1 and 1');
    }
    if (!Number.isInteger(topK) || topK < 1) throw new Error('topK must be a positive integer');
    if (!Number.isInteger(maxHistoryMessages) || maxHistoryMessages < 0) {
        throw new Error('maxHistoryMessages must be a non-negative integer');
    }
    if (!Number.isInteger(maxAgentSteps) || maxAgentSteps < 1) {
        throw new Error('maxAgentSteps must be a positive integer');
    }

    const retryOptions = { maxAttempts: DEFAULT_MAX_ATTEMPTS, baseDelayMs: DEFAULT_RETRY_BASE_DELAY_MS, ...retry };
    const docs = documents || [];
    // Passages already returned while answering the current question. Every
    // agent step resends all earlier tool results, so a passage repeated by a
    // later search or page read is replaced by a short reference instead of
    // being paid for (and read) again on every remaining step.
    const shown = new Set();
    const scope = { documentFilter, documents: docs, chunkStore, shown };

    const searchTool = createSearchTool(vectorStore, { scoreThreshold, defaultTopK: topK, ...scope });
    const pageTool = createPageContentTool(vectorStore, scope);
    const tools = [
        searchTool,
        pageTool,
        createExtractTablesTool(vectorStore, scope),
        createCalculatorTool(),
        createDocumentListTool(docs),
    ];
    if (tenantKey && graph.getDriver()) {
        const graphScope = { documents: docs, shown };
        tools.push(
            createGraphTool(tenantKey, graphScope),
            createCompareDocumentsTool(tenantKey, graphScope),
            createRelatedEntitiesTool(tenantKey, graphScope),
            createExploreRelationshipTool(tenantKey, graphScope),
        );
    }
    const toolByName = Object.fromEntries(tools.map((t) => [t.name, t]));
    const agentModel = model.bindTools(tools);
    const chatHistory = [];

    const invoke = (m, messages, label) => withRetry(() => m.invoke(messages), { label, ...retryOptions });

    function remember(question, answer) {
        chatHistory.push(new HumanMessage(question), new AIMessage(answer));
        if (chatHistory.length > maxHistoryMessages) {
            chatHistory.splice(0, chatHistory.length - maxHistoryMessages);
        }
        return answer;
    }

    /** Load prior turns (e.g. from the client), keeping only the most recent. */
    function loadHistory(messages = []) {
        for (const m of messages) {
            if (m instanceof HumanMessage || m instanceof AIMessage) chatHistory.push(m);
        }
        if (chatHistory.length > maxHistoryMessages) {
            chatHistory.splice(0, chatHistory.length - maxHistoryMessages);
        }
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
            logger.warn(`  ${tc.name} failed: ${errorMessage(err)}`);
            return JSON.stringify({ error: `${tc.name} failed: ${errorMessage(err)}. Try different arguments or another tool.` });
        }
    }

    // "Summarize page 4": read the page and answer from it directly. Only
    // when one document is in scope, otherwise "page 4" is ambiguous.
    async function answerFromPage(question, page) {
        shown.clear();
        const parsed = parseToolResult(await pageTool.invoke({ page }));
        if ((parsed.chunks ?? 0) === 0) return null;
        const messages = [
            new SystemMessage('You are a helpful assistant. Answer using only the provided page content. Cite the page number. If the content does not contain the answer, say you do not have enough information to answer that question.'),
            ...chatHistory.slice(-PROMPT_HISTORY),
            new HumanMessage(`Context from page ${page}:\n\n${parsed.content}\n\nQuestion: ${question}`),
        ];
        const result = await invoke(model, messages, 'Answering from page');
        return (result.ok && toText(result.value.content).trim()) || FALLBACK_ANSWER;
    }

    async function runAgent(question) {
        shown.clear();
        const messages = [
            new SystemMessage({ content: [{ type: 'text', text: systemPrompt(docs, Boolean(toolByName.query_graph)), cache_control: { type: 'ephemeral' } }] }),
            ...chatHistory.slice(-PROMPT_HISTORY),
            new HumanMessage(question),
        ];

        let finalAnswer = null;
        let hasContext = false;
        let hasCalculation = false;
        let searched = false;
        let nudged = false;
        let extraRound = false;

        // Search the question itself before the first model call, shown to
        // the model as a search it already made. Nearly every question's
        // first step was exactly this search, so a simple question now takes
        // one model round trip instead of two; the model still decides
        // whether to search further.
        const prefetchArgs = { query: question, topK };
        const prefetchRaw = await runTool({ name: searchTool.name, args: prefetchArgs });
        const prefetched = toolFoundContext(searchTool.name, parseToolResult(prefetchRaw));
        if (prefetched) {
            const id = 'prefetch_search';
            messages.push(
                new AIMessage({ content: '', tool_calls: [{ id, name: searchTool.name, args: prefetchArgs, type: 'tool_call' }] }),
                new ToolMessage({ tool_call_id: id, name: searchTool.name, content: prefetchRaw }),
            );
            searched = true;
            hasContext = true;
        }

        // Without prefetched evidence, force a tool call on the first step
        // where the model supports it. Some models reject tool_choice
        // "required"; for those, fall back to automatic tool choice (and
        // remember it) instead of failing.
        const modelKey = String(model?.model ?? model?.modelName ?? '');
        const firstStepModel = prefetched || NO_FORCED_TOOL_CHOICE.has(modelKey)
            ? agentModel
            : model.bindTools(tools, { tool_choice: 'required' });

        for (let step = 1; step <= maxAgentSteps; step++) {
            const stepModel = step === 1 ? firstStepModel : agentModel;
            let result = await invoke(stepModel, messages, `Agent step ${step}`);
            if (!result.ok && stepModel !== agentModel && /tool_choice/i.test(errorDetails(result))) {
                logger.info(`Model "${modelKey}" does not support forced tool calls; using automatic tool choice.`);
                NO_FORCED_TOOL_CHOICE.add(modelKey);
                result = await invoke(agentModel, messages, `Agent step ${step}`);
            }
            if (!result.ok) throw new Error(`Agent model call failed: ${result.message}`);

            const ai = result.value;
            messages.push(ai);
            const toolCalls = ai.tool_calls ?? [];
            const canContinue = step < maxAgentSteps;

            if (toolCalls.length === 0) {
                // Without forced tool choice a model may answer from memory.
                // Ask once for evidence before accepting an answer.
                if (!searched && !nudged && canContinue) {
                    nudged = true;
                    messages.push(new HumanMessage('Do not answer from memory. Use the tools to find the evidence in the documents first, then answer with citations.'));
                    continue;
                }
                const candidate = toText(ai.content);
                // One extra retrieval round for a blanket refusal. Partial
                // answers that cite evidence are accepted as they are.
                if (searched && !extraRound && canContinue && isBlanketRefusal(candidate)) {
                    extraRound = true;
                    logger.debug('Answer is a blanket refusal; trying one more retrieval round...');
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
            logger.debug(`Step ${step}: ${toolCalls.map((tc) => tc.name).join(', ')}`);
            const toolMessages = await Promise.all(toolCalls.map(async (tc) => {
                const raw = await runTool(tc);
                const parsed = parseToolResult(raw);
                if (toolFoundContext(tc.name, parsed)) hasContext = true;
                if (tc.name === 'calculate' && parsed.result != null) hasCalculation = true;
                return new ToolMessage({ tool_call_id: tc.id, name: tc.name, content: raw });
            }));
            messages.push(...toolMessages);
        }

        if (finalAnswer === null) {
            // Out of steps (or an empty reply): ask for a final answer. (The
            // question itself was already searched before the first step.)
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
            for (let attempt = 0; attempt < 2 && !finalAnswer?.trim(); attempt++) {
                const last = await invoke(finalizer, finalMessages, 'Finalizing answer');
                if (last.ok) finalAnswer = toText(last.value.content);
            }
        }

        // An answer after searching that rests on no evidence is not trusted.
        if (searched && !hasContext && !hasCalculation && finalAnswer && !isBlanketRefusal(finalAnswer)) {
            finalAnswer = FALLBACK_ANSWER;
        }
        return finalAnswer?.trim() ? finalAnswer : FALLBACK_ANSWER;
    }

    /** Answer one question; the turn is added to the session history. */
    async function ask(question) {
        const q = String(question ?? '').trim();
        if (isConversational(q)) return remember(q, cannedReply(q));

        const page = parsePageNumber(q);
        if (page && isSimplePageQuestion(q) && docs.length <= 1) {
            try {
                const answer = await answerFromPage(q, page);
                if (answer) return remember(q, answer);
            } catch (err) {
                logger.warn('Page shortcut failed, using the agent:', err.message);
            }
        }
        return remember(q, await runAgent(q));
    }

    return { ask, loadHistory, chatHistory };
}
