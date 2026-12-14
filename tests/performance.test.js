import test from 'node:test';
import assert from 'node:assert/strict';
import { ToolMessage } from '@langchain/core/messages';
import { createChatSession, isConversational } from '../src/retrieval/query.js';
import { createSearchTool, createExploreRelationshipTool } from '../src/retrieval/tools.js';
import { createChunkStore } from '../src/retrieval/chunkStore.js';
import { embedBatches } from '../src/ingestion/indexing.js';
import { extractEntitiesBatch } from '../src/graph/entityExtractor.js';
import { createPdfJobs } from '../src/jobs/pdfJobs.js';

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

const hit = (text, page = 1, id = `doc-${page}`) => [{ id, pageContent: text, metadata: { page, documentId: 'doc' } }, 0.9];

/** Fake model recording each call and the tool_choice it was bound with. */
function recordingModel(responses) {
    let i = 0;
    const calls = [];
    const model = {
        bindTools(_tools, opts) {
            return {
                async invoke(msgs) {
                    calls.push({ msgs: [...msgs], toolChoice: opts?.tool_choice ?? null });
                    return responses[Math.min(i++, responses.length - 1)];
                },
            };
        },
        async invoke(msgs) {
            calls.push({ msgs: [...msgs], toolChoice: null, plain: true });
            return responses[Math.min(i++, responses.length - 1)];
        },
    };
    return { model, calls };
}

// ------------------------------------------------------------- agent rounds

test('a simple question is answered in one model call from the prefetched search', async (t) => {
    silenceConsole(t);
    const vectorStore = { async similaritySearchWithScore() { return [hit('The fee is 2%.', 3)]; } };
    const { model, calls } = recordingModel([{ content: 'The fee is 2% [Page 3].' }]);
    const session = createChatSession({ vectorStore, model });

    assert.equal(await session.ask('What is the fee?'), 'The fee is 2% [Page 3].');
    assert.equal(calls.length, 1);
    // The model already sees the search result and is free to answer.
    assert.equal(calls[0].toolChoice, null);
    const prefetched = calls[0].msgs.find((m) => m instanceof ToolMessage);
    assert.match(String(prefetched.content), /The fee is 2%/);
});

test('without prefetched evidence the first step still has to call a tool', async (t) => {
    silenceConsole(t);
    const vectorStore = { async similaritySearchWithScore(q) { return q === 'fee schedule' ? [hit('Fees: 2%.', 3)] : []; } };
    const { model, calls } = recordingModel([
        { content: '', tool_calls: [{ id: 'a', name: 'search_documents', args: { query: 'fee schedule' } }] },
        { content: 'Fees are 2% [Page 3].' },
    ]);
    const session = createChatSession({ vectorStore, model });

    assert.equal(await session.ask('What is the fee?'), 'Fees are 2% [Page 3].');
    assert.equal(calls[0].toolChoice, 'required');
    assert.ok(!calls[0].msgs.some((m) => m instanceof ToolMessage));
});

test('a passage returned twice for one question is sent to the model only once', async (t) => {
    silenceConsole(t);
    const vectorStore = { async similaritySearchWithScore() { return [hit('Clause 7 sets the penalty at 5%.', 9, 'doc-41')]; } };
    const { model, calls } = recordingModel([
        { content: '', tool_calls: [{ id: 'b', name: 'search_documents', args: { query: 'penalty clause' } }] },
        { content: 'The penalty is 5% [Page 9].' },
    ]);
    const session = createChatSession({ vectorStore, model });
    await session.ask('What is the penalty?');

    const results = calls[1].msgs.filter((m) => m instanceof ToolMessage).map((m) => JSON.parse(String(m.content)));
    assert.equal(results.length, 2);
    assert.match(results[0].context, /Clause 7 sets the penalty/);
    assert.doesNotMatch(results[1].context, /Clause 7 sets the penalty/);
    assert.match(results[1].context, /\[Page 9 \| doc\]\n\(same passage as in an earlier tool result above\)/);
    assert.equal(results[1].count, 1, 'a repeated passage still counts as evidence');

    // The next question starts afresh.
    const before = calls.length;
    await session.ask('And the penalty again?');
    const fresh = calls[before].msgs.find((m) => m instanceof ToolMessage);
    assert.match(String(fresh.content), /Clause 7 sets the penalty/);
});

test('search tool without a shown-set always returns full passages', async (t) => {
    silenceConsole(t);
    const vectorStore = { async similaritySearchWithScore() { return [hit('Same text.', 1, 'doc-1')]; } };
    const search = createSearchTool(vectorStore, { scoreThreshold: 0.1 });
    for (let i = 0; i < 2; i++) {
        assert.match(JSON.parse(await search.invoke({ query: `q${i}` })).context, /Same text\./);
    }
});

// --------------------------------------------------------------- small talk

test('greetings are answered without any model call; questions after a greeting are not small talk', async (t) => {
    silenceConsole(t);
    for (const s of ['Hi', 'hi there!', 'thanks a lot', 'ok thanks', 'Hello, how are you?', 'great work', 'bye']) {
        assert.equal(isConversational(s), true, s);
    }
    for (const s of ['hi what is EBITDA', 'Hi, what is the revenue?', 'ok so what was revenue', 'thanks, and page 5?', 'Thanks to whom does the estate pass?']) {
        assert.equal(isConversational(s), false, s);
    }
    const vectorStore = { async similaritySearchWithScore() { throw new Error('must not search'); } };
    const { model, calls } = recordingModel([{ content: 'x' }]);
    const session = createChatSession({ vectorStore, model });
    assert.equal(await session.ask('thank you!'), "You're welcome! Let me know if you have any other questions about the document.");
    assert.equal(calls.length, 0);
});

// -------------------------------------------------------------- chunk store

test('chunk store builds one index and restricts results to the selected documents', async () => {
    let loads = 0;
    const store = createChunkStore(async () => {
        loads++;
        return [
            { documentId: 'a', name: 'A.pdf', chunks: [{ text: 'Debenture coupon rate 9.1 percent', page: 2 }, { text: 'Board of directors', page: 3 }] },
            { documentId: 'b', name: 'B.pdf', chunks: [{ text: 'Debenture coupon rate 7.5 percent', page: 1 }] },
        ];
    });
    const all = await store.keywordSearch({ query: 'debenture coupon rate', k: 5 });
    assert.deepEqual(all.map((h) => h.documentId).sort(), ['a', 'b']);
    const onlyB = await store.keywordSearch({ query: 'debenture coupon rate', k: 5, documentIds: ['b'] });
    assert.deepEqual(onlyB.map((h) => h.id), ['b-0']);
    assert.equal(await store.hasChunks(['b']), true);
    assert.equal(await store.hasChunks(['zzz']), false);
    assert.deepEqual((await store.getPageChunks({ page: 3, documentIds: ['a'] })).map((c) => c.text), ['Board of directors']);
    assert.equal(loads, 1);
});

test('chunk store retries loading after a failure', async () => {
    let n = 0;
    const store = createChunkStore(async () => {
        n++;
        if (n === 1) throw new Error('db down');
        return [{ documentId: 'a', name: 'A.pdf', chunks: [{ text: 'hello world', page: 1 }] }];
    });
    await assert.rejects(store.hasChunks(null), /db down/);
    assert.equal(await store.hasChunks(null), true);
});

// ------------------------------------------------------------------ indexing

test('embedBatches embeds several batches at once and keeps batch order', async (t) => {
    silenceConsole(t);
    let active = 0;
    let peak = 0;
    const embeddingModel = {
        async embedDocuments(texts) {
            active++; peak = Math.max(peak, active);
            // Earlier batches finish later, to check the order is kept.
            await new Promise((r) => setTimeout(r, 20 - texts[0].length));
            active--;
            return texts.map(() => [0.1, 0.2]);
        },
    };
    const docs = Array.from({ length: 8 }, (_, i) => ({ pageContent: 'x'.repeat(8 - i), metadata: {} }));
    const ids = docs.map((_, i) => `d-${i}`);
    const result = await embedBatches(docs, ids, embeddingModel, 2, { maxAttempts: 1, baseDelayMs: 1 });
    assert.ok(peak > 1, 'batches ran concurrently');
    assert.deepEqual(result.prepared.map((b) => b.number), [1, 2, 3, 4]);
    assert.equal(result.embedded, 8);
});

// ---------------------------------------------------------- graph extraction

test('invalid JSON from the extraction model is not retried with the same prompt', async (t) => {
    silenceConsole(t);
    let calls = 0;
    const model = { async invoke() { calls++; return { content: '{"passages": [ {"entities": [' }; } };
    assert.equal(await extractEntitiesBatch('prompt', model, { maxAttempts: 3 }), null);
    assert.equal(calls, 1);
});

test('graph builds use their own queue so they never delay indexing', () => {
    const queued = { index: [], graph: [] };
    const fakeQueue = (name) => ({
        enqueue: (job) => { queued[name].push(job.id); return Promise.resolve(); },
        position: (id) => (queued[name].includes(id) ? queued[name].indexOf(id) + 1 : 0),
    });
    const jobs = createPdfJobs({ queue: fakeQueue('index'), graphQueue: fakeQueue('graph'), sharedIndexName: 'idx' });
    jobs.enqueueIndex({ _id: 'p1', userId: 'u' });
    jobs.enqueueGraph({ _id: 'p2', userId: 'u' });
    assert.deepEqual(queued, { index: ['index:p1'], graph: ['graph:p2'] });
    assert.equal(jobs.queuePosition({ _id: 'p2' }), 1);
});

test('explore_relationship runs independent graph queries concurrently', async (t) => {
    silenceConsole(t);
    let active = 0;
    let peak = 0;
    const slow = async (value) => {
        active++; peak = Math.max(peak, active);
        await new Promise((r) => setTimeout(r, 5));
        active--;
        return value;
    };
    const g = {
        getDriver: () => ({}),
        linkEntities: (_i, m) => slow([{ name: m, type: 'Person' }]),
        queryGraph: () => slow({ records: [] }),
        getChunksByIds: async () => [],
    };
    const tool = createExploreRelationshipTool('idx', { documents: [{ documentId: 'd', name: 'D.pdf' }], graphClient: g });
    const out = JSON.parse(await tool.invoke({ entities: ['A', 'B', 'C'] }));
    assert.equal(out.connections.length, 3);
    assert.deepEqual(out.connections.map((c) => c.between), [['A', 'B'], ['A', 'C'], ['B', 'C']]);
    assert.ok(peak >= 3, `expected concurrent queries, peak was ${peak}`);
});
