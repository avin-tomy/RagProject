import test from 'node:test';
import assert from 'node:assert/strict';
import { createChatSession, FALLBACK_ANSWER, isConversational } from '../src/retrieval/query.js';
import { formatScoreRange } from '../src/utils/scoreRange.js';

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

function createVectorStore(handler) {
    const calls = [];
    return {
        calls,
        async similaritySearchWithScore(query, topK, filter) {
            calls.push({ query, topK, filter });
            return handler(query, topK, calls.length);
        },
    };
}

const highScore = (pageContent, page = 1) => [{ pageContent, metadata: { page } }, 0.92];
const lowScore = (pageContent) => [{ pageContent, metadata: { page: 99 } }, 0.1];

/** A fake chat model that returns the given responses in order. */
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

const search = (id, query) => ({ id, name: 'search_documents', args: { query } });

test('the agent calls search_documents and answers from its context', async (t) => {
    silenceConsole(t);
    const vectorStore = createVectorStore(() => [highScore('Event loop details.')]);
    const { model, calls } = createAgentModel([
        { content: '', tool_calls: [search('c1', 'event loop')] },
        { content: 'The event loop handles async callbacks [Page 1].' },
    ]);
    const session = createChatSession({ vectorStore, model, maxAgentSteps: 3 });

    const answer = await session.ask('What is the event loop?');

    assert.equal(answer, 'The event loop handles async callbacks [Page 1].');
    assert.equal(calls.length, 2);
    // The question itself is searched before the first model call.
    assert.deepEqual(vectorStore.calls.map((c) => c.query), ['What is the event loop?', 'event loop']);
    assert.equal(session.chatHistory[1].content, answer);
});

test('the agent can search several times before answering', async (t) => {
    silenceConsole(t);
    const vectorStore = createVectorStore(() => [highScore('Details.')]);
    const { model } = createAgentModel([
        { content: '', tool_calls: [search('a', 'streams'), search('b', 'buffers')] },
        { content: '', tool_calls: [search('c', 'streams vs buffers')] },
        { content: 'Streams and buffers differ [Page 1].' },
    ]);
    const session = createChatSession({ vectorStore, model, maxAgentSteps: 5 });

    await session.ask('Compare streams and buffers');

    assert.equal(vectorStore.calls.length, 4); // the question, then the agent's three searches
});

test('small talk is answered without searching', async (t) => {
    silenceConsole(t);
    const vectorStore = createVectorStore(() => [highScore('Irrelevant.')]);
    const { model } = createAgentModel([{ content: 'Hello! How can I help you today?' }]);
    const session = createChatSession({ vectorStore, model });

    assert.equal(await session.ask('Hi'), 'Hello! How can I help you today?');
    assert.equal(vectorStore.calls.length, 0);
    assert.equal(isConversational('thanks a lot'), true);
    assert.equal(isConversational('Thanks to whom does the estate pass?'), false);
});

test('the agent stops after maxAgentSteps and still answers', async (t) => {
    silenceConsole(t);
    const vectorStore = createVectorStore(() => [highScore('Details.')]);
    const { model } = createAgentModel([
        { content: '', tool_calls: [search('x', 'q1')] },
        { content: '', tool_calls: [search('y', 'q2')] },
        { content: 'Final answer [Page 1].' },
    ]);
    const session = createChatSession({ vectorStore, model, maxAgentSteps: 2 });

    assert.equal(await session.ask('Question'), 'Final answer [Page 1].');
    assert.equal(vectorStore.calls.length, 3); // the question, then q1 and q2
});

test('an answer that rests on no evidence becomes the fallback', async (t) => {
    silenceConsole(t);
    const vectorStore = createVectorStore(() => [lowScore('Irrelevant.')]);
    const { model } = createAgentModel([
        { content: '', tool_calls: [search('c1', 'nothing')] },
        { content: 'I found something anyway.' },
    ]);
    const session = createChatSession({ vectorStore, model, scoreThreshold: 0.6 });

    assert.equal(await session.ask('Unknown topic'), FALLBACK_ANSWER);
});

test('a simple page question reads the page instead of running the agent', async (t) => {
    silenceConsole(t);
    const vectorStore = createVectorStore(() => [highScore('Page four text.', 4)]);
    const { model, calls } = createAgentModel([{ content: 'Page 4 says hello [Page 4].' }]);
    const session = createChatSession({ vectorStore, model, documents: [{ documentId: 'd1', name: 'A.pdf' }] });

    assert.equal(await session.ask('Summarize page 4'), 'Page 4 says hello [Page 4].');
    assert.equal(calls.length, 1);
    assert.match(calls[0].at(-1).content, /Context from page 4/);
});

test('history is pruned to maxHistoryMessages', async (t) => {
    silenceConsole(t);
    const vectorStore = createVectorStore(() => [highScore('Details.')]);
    const { model } = createAgentModel([
        { content: '', tool_calls: [search('a', 'first')] },
        { content: 'First answer [Page 1].' },
        { content: '', tool_calls: [search('b', 'second')] },
        { content: 'Second answer [Page 1].' },
    ]);
    const session = createChatSession({ vectorStore, model, maxHistoryMessages: 2 });

    await session.ask('First question');
    await session.ask('Second question');
    assert.deepEqual(session.chatHistory.map((m) => m.content), ['Second question', 'Second answer [Page 1].']);
});

test('createChatSession validates its dependencies and options', () => {
    const vectorStore = createVectorStore(() => []);
    const { model } = createAgentModel([]);
    assert.throws(() => createChatSession({ model }), /requires a vectorStore/);
    assert.throws(() => createChatSession({ vectorStore }), /requires a chat model/);
    assert.throws(() => createChatSession({ vectorStore, model, scoreThreshold: 2 }), /scoreThreshold/);
    assert.throws(() => createChatSession({ vectorStore, model, topK: 0 }), /topK/);
    assert.throws(() => createChatSession({ vectorStore, model, maxHistoryMessages: -1 }), /maxHistoryMessages/);
    assert.throws(() => createChatSession({ vectorStore, model, maxAgentSteps: 0 }), /maxAgentSteps/);
});

test('formatScoreRange summarizes finite scores', () => {
    assert.equal(formatScoreRange([0.61, 0.93]), '0.610-0.930');
    assert.equal(formatScoreRange([0.5]), '0.500-0.500');
    assert.equal(formatScoreRange([Number.NaN, 0.4]), '0.400-0.400');
    assert.equal(formatScoreRange([]), null);
});
