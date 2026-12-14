import test from 'node:test';
import assert from 'node:assert/strict';
import { HumanMessage, AIMessage, ToolMessage } from '@langchain/core/messages';
import { createChatSession, toolFoundContext, isBlanketRefusal, FALLBACK_ANSWER } from '../src/retrieval/query.js';

function silenceConsole(t) {
    const originals = {};
    for (const method of ['log', 'warn', 'error']) {
        originals[method] = console[method];
        console[method] = () => {};
    }
    t.after(() => {
        for (const method of ['log', 'warn', 'error']) console[method] = originals[method];
    });
}

function createAgentModel(responses) {
    let i = 0;
    const calls = [];
    const invoke = async (msgs) => {
        calls.push(msgs);
        const r = responses[Math.min(i, responses.length - 1)];
        i++;
        return r;
    };
    return { model: { bindTools: () => ({ invoke }), invoke }, calls };
}

const hit = (text, page = 1) => [{ id: `doc-${page}`, pageContent: text, metadata: { page, documentId: 'doc' } }, 0.9];

test('a failing tool does not abort the answer; the error goes back to the model', async (t) => {
    silenceConsole(t);
    const vectorStore = {
        async similaritySearchWithScore(query) {
            if (query === 'rate') throw Object.assign(new Error('Invalid filter'), { status: 400 });
            return [hit('Rates are 8.5% [fact].', 2)];
        },
    };
    const { model, calls } = createAgentModel([
        { content: '', tool_calls: [{ id: 'a', name: 'search_documents', args: { query: 'rate' } }] },
        { content: '', tool_calls: [{ id: 'b', name: 'search_documents', args: { query: 'interest rate' } }] },
        { content: 'The rate is 8.5% [Page 2].' },
    ]);
    const session = createChatSession({ vectorStore, model, maxAgentSteps: 4 });

    await session.ask('What is the interest rate?');

    const firstToolResult = calls[1].find((m) => m instanceof ToolMessage && m.tool_call_id === 'a');
    assert.match(String(firstToolResult.content), /search_documents failed: .*Invalid filter/);
    assert.equal(session.chatHistory.at(-1).content, 'The rate is 8.5% [Page 2].');
});

test('an unknown tool name is reported to the model instead of crashing', async (t) => {
    silenceConsole(t);
    const vectorStore = { async similaritySearchWithScore() { return [hit('Fact.')]; } };
    const { model, calls } = createAgentModel([
        { content: '', tool_calls: [{ id: 'a', name: 'nonexistent_tool', args: {} }, { id: 'b', name: 'search_documents', args: { query: 'x' } }] },
        { content: 'Answer [Page 1].' },
    ]);
    const session = createChatSession({ vectorStore, model });
    await session.ask('Question about x');
    const toolResult = JSON.parse(String(calls[1].find((m) => m instanceof ToolMessage && m.tool_call_id === 'a').content));
    assert.match(toolResult.error, /Unknown tool "nonexistent_tool"/);
    assert.equal(session.chatHistory.at(-1).content, 'Answer [Page 1].');
});

test('a partial answer with citations is accepted without forcing more retrieval', async (t) => {
    silenceConsole(t);
    const vectorStore = { async similaritySearchWithScore() { return [hit('CRAR was 38.7%.', 4)]; } };
    const partial = 'CRAR was 38.7% [Page 4]. The document does not mention the 2026 target.';
    const { model, calls } = createAgentModel([
        { content: '', tool_calls: [{ id: 'a', name: 'search_documents', args: { query: 'CRAR' } }] },
        { content: partial },
    ]);
    const session = createChatSession({ vectorStore, model, maxAgentSteps: 6 });
    await session.ask('What was CRAR and what is the 2026 target?');
    assert.equal(calls.length, 2);
    assert.equal(session.chatHistory.at(-1).content, partial);
});

test('a blanket refusal triggers exactly one extra retrieval round', async (t) => {
    silenceConsole(t);
    const vectorStore = { async similaritySearchWithScore() { return [hit('Something.')]; } };
    const refusal = "I don't have enough information to answer that question.";
    const { model, calls } = createAgentModel([
        { content: '', tool_calls: [{ id: 'a', name: 'search_documents', args: { query: 'q' } }] },
        { content: refusal },
        { content: '', tool_calls: [{ id: 'b', name: 'search_documents', args: { query: 'q2' } }] },
        { content: refusal },
    ]);
    const session = createChatSession({ vectorStore, model, maxAgentSteps: 8 });
    await session.ask('Something the document lacks');
    assert.equal(calls.length, 4);
    // The honest refusal is kept rather than forcing an answer from weak context.
    assert.equal(session.chatHistory.at(-1).content, refusal);
});

test('the finalizer asks for an honest answer, not a forced one', async (t) => {
    silenceConsole(t);
    const vectorStore = { async similaritySearchWithScore() { return [hit('Details.')]; } };
    const { model, calls } = createAgentModel([
        { content: '', tool_calls: [{ id: 'x', name: 'search_documents', args: { query: 'q1' } }] },
        { content: 'Final [Page 1].' },
    ]);
    const session = createChatSession({ vectorStore, model, maxAgentSteps: 1 });
    await session.ask('Question');
    const instruction = String(calls.at(-1).at(-1).content);
    assert.doesNotMatch(instruction, /judged relevant|never a blanket/);
    assert.match(instruction, /do not cover/);
    assert.equal(session.chatHistory.at(-1).content, 'Final [Page 1].');
});

test('toolFoundContext counts every evidence-producing tool', () => {
    assert.equal(toolFoundContext('get_related_entities', { relations: [{ from: 'a' }] }), true);
    assert.equal(toolFoundContext('get_related_entities', { relations: [], context: '[Page 1 | a]\ntext' }), true);
    assert.equal(toolFoundContext('compare_documents', { sharedEntities: [{ name: 'x' }] }), true);
    assert.equal(toolFoundContext('extract_tables', { content: 'rows', hasTables: false }), true);
    assert.equal(toolFoundContext('query_graph', { records: [{}] }), true);
    assert.equal(toolFoundContext('search_documents', { error: 'boom', count: 3 }), false);
    assert.equal(toolFoundContext('calculate', { result: 1 }), false);
});

test('isBlanketRefusal distinguishes refusals from partial answers', () => {
    assert.equal(isBlanketRefusal(FALLBACK_ANSWER), true);
    assert.equal(isBlanketRefusal('The document does not mention a fee.'), true);
    assert.equal(isBlanketRefusal('The fee is 1% [Page 3]; the document does not mention the cap.'), false);
    assert.equal(isBlanketRefusal('The fee is 1% [Page 3].'), false);
});

test('loadHistory keeps only the most recent messages', () => {
    const vectorStore = { async similaritySearchWithScore() { return []; } };
    const { model } = createAgentModel([{ content: 'x' }]);
    const session = createChatSession({ vectorStore, model, maxHistoryMessages: 4 });
    session.loadHistory(Array.from({ length: 10 }, (_, i) => (i % 2 ? new AIMessage(`a${i}`) : new HumanMessage(`q${i}`))));
    assert.deepEqual(session.chatHistory.map((m) => m.content), ['q6', 'a7', 'q8', 'a9']);
});

test('models that reject tool_choice "required" fall back to automatic tool choice', async (t) => {
    silenceConsole(t);
    // Nothing found for the question as asked, so the first step is not
    // given prefetched evidence and would force a tool call.
    const vectorStore = { async similaritySearchWithScore(query) { return query === 'RHFL' ? [hit('RHFL is a housing finance company.', 2)] : []; } };
    const responses = [
        // Without forced tools the model first tries to answer from memory...
        { content: 'RHFL is a bank.' },
        // ...is asked to use tools, searches, then answers with a citation.
        { content: '', tool_calls: [{ id: 's1', name: 'search_documents', args: { query: 'RHFL' } }] },
        { content: 'RHFL is a housing finance company [Page 2].' },
    ];
    let i = 0;
    const calls = [];
    const model = {
        bindTools(_tools, opts) {
            return {
                async invoke(msgs) {
                    if (opts?.tool_choice === 'required') {
                        throw Object.assign(new Error('400 tool_choice: type "any" is not supported for this model'), { status: 400 });
                    }
                    calls.push(msgs);
                    return responses[Math.min(i++, responses.length - 1)];
                },
            };
        },
        async invoke() { return { content: 'x' }; },
    };
    // Non-enumerable, like a real model's name, so LangChain does not treat it as a step.
    Object.defineProperty(model, 'model', { value: 'strict-provider-model', enumerable: false });
    const session = createChatSession({ vectorStore, model, maxAgentSteps: 5 });
    await session.ask('What is RHFL?');
    assert.equal(session.chatHistory.at(-1).content, 'RHFL is a housing finance company [Page 2].');
    assert.ok(calls.some((msgs) => msgs.some((m) => /Do not answer from memory/.test(String(m.content)))));
});
