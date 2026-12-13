import test from 'node:test';
import assert from 'node:assert/strict';
import {
    createCalculatorTool,
    normalizeExpression,
    resolveDocument,
    createSearchTool,
    createPageContentTool,
    createExtractTablesTool,
    findTableLines,
} from '../src/retrieval/tools.js';
import { createChunkStore, reciprocalRankFusion, tokenize } from '../src/retrieval/chunkStore.js';
import { matchDocument, isSimplePageQuestion, parsePageNumber } from '../src/utils/documentMatcher.js';
import { canonicalType, canonicalRelation, buildEntityCanonicalizer } from '../src/graph/graphBuilder.js';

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

async function calc(expression) {
    return JSON.parse(await createCalculatorTool().invoke({ expression }));
}

// ---------------------------------------------------------------- calculator

test('calculate treats ^ as a power, not XOR', async () => {
    assert.equal((await calc('(1+0.01)^12')).result, 1.126825);
    assert.equal((await calc('100000*(1+0.085)^20')).result, 511204.612462);
});

test('calculate understands percentages and keeps modulo', async () => {
    assert.equal((await calc('12% * 5000')).result, 600);
    assert.equal((await calc('5000 * 12 %')).result, 600);
    assert.equal((await calc('10 % 3')).result, 1);
});

test('calculate strips thousands separators and rejects stray commas', async () => {
    assert.equal((await calc('1,725 - 1,541')).result, 184);
    assert.equal((await calc('pow(1.01, 12)')).result, 1.126825);
    assert.match((await calc('2,3')).error, /comma/i);
});

test('calculate rejects anything but arithmetic', async () => {
    for (const bad of ['process.exit()', 'Math.constructor', 'Math.abs.constructor("x")', 'require("fs")']) {
        assert.ok((await calc(bad)).error, bad);
    }
    assert.deepEqual(normalizeExpression(''), { error: 'Empty expression' });
});

// ----------------------------------------------------------- document scoping

const DOCS = [
    { name: 'Annual Report 2023.pdf', documentId: 'd23' },
    { name: 'Annual Report 2024.pdf', documentId: 'd24' },
    { name: 'Loan Policy.pdf', documentId: 'dlp' },
];

test('resolveDocument matches exactly, refuses ambiguity and unknown names', () => {
    assert.equal(resolveDocument('Annual Report 2024.pdf', DOCS).doc.documentId, 'd24');
    assert.equal(resolveDocument('loan policy', DOCS).doc.documentId, 'dlp');
    assert.match(resolveDocument('Annual Report', DOCS).error, /several documents/);
    assert.match(resolveDocument('Budget', DOCS).error, /No document named/);
});

test('search tool reports an unknown document instead of silently searching everything', async (t) => {
    silenceConsole(t);
    let called = false;
    const vectorStore = { async similaritySearchWithScore() { called = true; return []; } };
    const search = createSearchTool(vectorStore, { scoreThreshold: 0.1, documents: DOCS });
    const out = JSON.parse(await search.invoke({ query: 'revenue', document: 'Budget' }));
    assert.match(out.error, /No document named/);
    assert.equal(called, false);
});

test('search tool fuses keyword hits with vector hits and labels sources', async (t) => {
    silenceConsole(t);
    const vectorStore = {
        async similaritySearchWithScore() {
            return [[{ id: 'd23-0', pageContent: 'General overview of results.', metadata: { page: 1, documentId: 'd23' } }, 0.8]];
        },
    };
    const chunkStore = createChunkStore(async () => [
        { documentId: 'd23', name: 'Annual Report 2023.pdf', chunks: [
            { text: 'General overview of results.', page: 1 },
            { text: 'CRAR stood at 38.7% as of June 2025.', page: 4 },
        ] },
    ]);
    const search = createSearchTool(vectorStore, { scoreThreshold: 0.1, documents: DOCS.slice(0, 1), chunkStore });
    const out = JSON.parse(await search.invoke({ query: 'CRAR June 2025' }));
    assert.equal(out.count, 2);
    assert.match(out.context, /\[Page 4 \| Annual Report 2023\.pdf\]\nCRAR stood at 38\.7%/);
});

test('page tool returns chunks in reading order with document labels', async (t) => {
    silenceConsole(t);
    const vectorStore = { async similaritySearchWithScore() { throw new Error('should not be used'); } };
    const chunkStore = createChunkStore(async () => [
        { documentId: 'd23', name: 'Annual Report 2023.pdf', chunks: [
            { text: 'first', page: 3 },
            { text: 'second spans 3-5', page: 3, pageEnd: 5 },
            { text: 'third', page: 4 },
            { text: 'fourth', page: 6 },
        ] },
    ]);
    const tool = createPageContentTool(vectorStore, { documents: DOCS.slice(0, 1), chunkStore });
    const out = JSON.parse(await tool.invoke({ page: 4 }));
    assert.equal(out.chunks, 2);
    assert.ok(out.content.indexOf('second spans') < out.content.indexOf('third'));
    assert.match(out.content, /\[Page 3-5 \| Annual Report 2023\.pdf\]/);
});

test('page tool falls back to vectors sorted by chunk index', async (t) => {
    silenceConsole(t);
    const vectorStore = {
        async similaritySearchWithScore() {
            return [
                [{ id: 'd23-7', pageContent: 'later', metadata: { page: 2, documentId: 'd23' } }, 0.9],
                [{ id: 'd23-6', pageContent: 'earlier', metadata: { page: 2, documentId: 'd23' } }, 0.2],
            ];
        },
    };
    const tool = createPageContentTool(vectorStore, { documents: DOCS.slice(0, 1) });
    const out = JSON.parse(await tool.invoke({ page: 2 }));
    assert.ok(out.content.indexOf('earlier') < out.content.indexOf('later'));
});

test('extract_tables returns page content and detects table rows', async (t) => {
    silenceConsole(t);
    const chunkStore = createChunkStore(async () => [
        { documentId: 'd', name: 'R.pdf', chunks: [{ text: 'Intro text\nTotal income | 1,541 | 1,725 | 441\nCRAR 34.0% 37.1% 38.7%', page: 4 }] },
    ]);
    const tool = createExtractTablesTool({}, { documents: [{ name: 'R.pdf', documentId: 'd' }], chunkStore });
    const out = JSON.parse(await tool.invoke({ page: 4 }));
    assert.equal(out.hasTables, true);
    assert.deepEqual(out.tableLines, ['Total income | 1,541 | 1,725 | 441', 'CRAR 34.0% 37.1% 38.7%']);
    assert.deepEqual(findTableLines('Just a sentence.'), []);
});

// ---------------------------------------------------------------- chunk store

test('BM25 keyword search finds exact terms and ignores weak overlaps', async () => {
    const store = createChunkStore(async () => [
        { documentId: 'a', name: 'A.pdf', chunks: [
            { text: 'The company has a rating of [ICRA]AA- (Stable).', page: 1 },
            { text: 'Commercial paper of Rs. 800 crore rated [ICRA]A1+.', page: 2 },
            { text: 'Unrelated discussion of the company history.', page: 3 },
        ] },
    ]);
    const hits = await store.keywordSearch({ query: 'commercial paper rating 800', k: 3 });
    assert.equal(hits[0].page, 2);
    assert.ok(hits.every((h) => h.page !== 3));
    assert.deepEqual(tokenize('Rs. 3,000.00 crore'), ['rs', '3000.00', 'crore']);
});

test('reciprocalRankFusion merges and de-duplicates by id', () => {
    const fused = reciprocalRankFusion([[{ id: 'x' }, { id: 'y' }], [{ id: 'y' }, { id: 'z' }]], { limit: 3 });
    assert.deepEqual(fused.map((f) => f.id), ['y', 'x', 'z']);
});

// ---------------------------------------------------------- question routing

test('matchDocument never narrows comparative questions to one document', () => {
    const docs = [
        { name: 'Python Notes.pdf', documentId: 'p' },
        { name: 'Java Notes.pdf', documentId: 'j' },
    ];
    assert.equal(matchDocument('Compare exception handling in Python notes and Java notes', docs).matched, null);
    assert.equal(matchDocument('What does the Java notes say about generics?', docs).matched.documentId, 'j');
    // "in" inside "explain" must not be treated as a document reference.
    assert.equal(matchDocument('Explain the testing approach', docs).matched, null);
    assert.equal(matchDocument('What is the policy?', docs).suggestion, null);
});

test('isSimplePageQuestion only accepts single-page, single-part questions', () => {
    assert.equal(isSimplePageQuestion('Summarize page 4'), true);
    assert.equal(isSimplePageQuestion('What does page 3 say about fees?'), true);
    assert.equal(isSimplePageQuestion('Compare page 4 ratings with the outlook'), false);
    assert.equal(isSimplePageQuestion('What is on page 4 and page 5?'), false);
    assert.equal(isSimplePageQuestion('What is on pages 4-5?'), false);
    assert.equal(parsePageNumber('the homepage 3'), null);
});

// -------------------------------------------------------------- graph builder

test('graph canonicalization merges case and type variants', () => {
    assert.equal(canonicalType('financial metric'), 'FinancialMetric');
    assert.equal(canonicalType(''), 'Entity');
    assert.equal(canonicalRelation('has rating'), 'HAS_RATING');
    const canon = buildEntityCanonicalizer(
        [
            { name: 'Interest Rate', type: 'Concept' },
            { name: 'interest  rate', type: 'concept' },
            { name: 'Interest rate', type: 'Term' },
            { name: 'RHFL', type: undefined },
        ],
        [{ name: 'RHFL', type: 'Organization' }]
    );
    const ir = canon('INTEREST RATE');
    assert.deepEqual({ name: ir.name, type: ir.type }, { name: 'Interest Rate', type: 'Concept' });
    const rhfl = canon('rhfl');
    assert.deepEqual({ name: rhfl.name, type: rhfl.type }, { name: 'RHFL', type: 'Organization' });
});
