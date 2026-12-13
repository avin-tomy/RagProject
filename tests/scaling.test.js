import test from 'node:test';
import assert from 'node:assert/strict';
import { createJobQueue } from '../src/jobs/jobQueue.js';
import { createLimiter } from '../src/utils/limiter.js';
import { createChunkCache } from '../src/retrieval/chunkCache.js';
import { assignDisplayNames } from '../src/utils/displayNames.js';
import { listDocumentVectorIds, deleteDocumentVectors, fetchDocumentChunks } from '../src/retrieval/vectorIndex.js';
import { migrateToSharedIndex, parseMigrateArgs } from '../scripts/migratePinecone.js';

const tick = () => new Promise((r) => setImmediate(r));

function deferred() {
    let resolve;
    const promise = new Promise((r) => { resolve = r; });
    return { promise, resolve };
}

// ------------------------------------------------------------------ job queue

test('job queue limits global and per-user concurrency and stays fair', async () => {
    const queue = createJobQueue({ concurrency: 2, perUserConcurrency: 1, logger: { error() {} } });
    const started = [];
    const gates = {};
    const job = (id, userId) => {
        gates[id] = deferred();
        return queue.enqueue({ id, userId, run: async () => { started.push(id); await gates[id].promise; } });
    };
    // User A uploads three PDFs, then user B uploads one.
    job('a1', 'A'); job('a2', 'A'); job('a3', 'A'); job('b1', 'B');
    await tick();
    // A's second PDF must not block B: one job per user, two in total.
    assert.deepEqual(started, ['a1', 'b1']);
    assert.equal(queue.position('a2'), 1);
    assert.equal(queue.position('a3'), 2);

    gates.a1.resolve(); await tick(); await tick();
    assert.deepEqual(started, ['a1', 'b1', 'a2']);
    gates.b1.resolve(); await tick(); await tick();
    assert.deepEqual(started, ['a1', 'b1', 'a2'], 'a3 waits: user A already has a job running');
    gates.a2.resolve(); await tick(); await tick();
    assert.deepEqual(started, ['a1', 'b1', 'a2', 'a3']);
    gates.a3.resolve();
});

test('job queue ignores duplicate ids and survives failing jobs', async () => {
    const queue = createJobQueue({ concurrency: 1, logger: { error() {} } });
    let runs = 0;
    const p1 = queue.enqueue({ id: 'x', userId: 'u', run: async () => { runs++; throw new Error('boom'); } });
    queue.enqueue({ id: 'x', userId: 'u', run: async () => { runs++; } });
    await p1;
    await queue.enqueue({ id: 'y', userId: 'u', run: async () => { runs++; } });
    assert.equal(runs, 2);
    assert.equal(queue.isQueued('x'), false);
});

test('limiter caps concurrent tasks', async () => {
    const limit = createLimiter(2);
    let active = 0;
    let peak = 0;
    await Promise.all(Array.from({ length: 6 }, () => limit(async () => {
        active++; peak = Math.max(peak, active);
        await tick();
        active--;
    })));
    assert.equal(peak, 2);
});

// ---------------------------------------------------------------- chunk cache

test('chunk cache reuses a user store until their documents change', async () => {
    let loads = 0;
    const cache = createChunkCache({
        loadDocuments: async (docs) => {
            loads++;
            return docs.map((d) => ({ ...d, chunks: [{ text: `text of ${d.documentId} about rates`, page: 1 }] }));
        },
    });
    const docs = [{ documentId: 'a', name: 'A.pdf', chunkCount: 1 }];
    const [s1, s2] = await Promise.all([cache.get('u1', docs), cache.get('u1', docs)]);
    assert.equal(s1, s2, 'concurrent requests share one load');
    assert.equal(loads, 1);
    assert.equal((await cache.get('u1', docs)), s1);
    assert.equal(loads, 1);

    // A new upload changes the signature -> reload.
    await cache.get('u1', [...docs, { documentId: 'b', name: 'B.pdf', chunkCount: 1 }]);
    assert.equal(loads, 2);
    cache.invalidate('u1');
    await cache.get('u1', docs);
    assert.equal(loads, 3);
});

test('chunk cache evicts least-recently-used users and expired entries', async () => {
    let t = 0;
    const cache = createChunkCache({
        maxUsers: 2,
        ttlMs: 1000,
        now: () => t,
        loadDocuments: async (docs) => docs.map((d) => ({ ...d, chunks: [{ text: 'x' }] })),
    });
    const docs = [{ documentId: 'a', name: 'A.pdf' }];
    await cache.get('u1', docs); t += 10;
    await cache.get('u2', docs); t += 10;
    await cache.get('u3', docs);
    assert.equal(cache.stats().users, 2);
    t += 5000;
    await cache.get('u4', docs);
    assert.equal(cache.stats().users, 1);
});

// -------------------------------------------------------------- display names

test('duplicate file names get distinct display names in upload order', () => {
    const names = assignDisplayNames([
        { _id: '3', originalName: 'Report.pdf', createdAt: '2026-01-03' },
        { _id: '1', originalName: 'report.pdf', createdAt: '2026-01-01' },
        { _id: '2', originalName: 'Report.pdf', createdAt: '2026-01-02' },
        { _id: '4', originalName: 'Other.pdf', createdAt: '2026-01-04' },
    ]);
    assert.equal(names.get('1'), 'report.pdf');
    assert.equal(names.get('2'), 'Report (2).pdf');
    assert.equal(names.get('3'), 'Report (3).pdf');
    assert.equal(names.get('4'), 'Other.pdf');
});

// ------------------------------------------------------------ vector helpers

function fakeNamespace(ids) {
    const store = new Map(ids.map((id) => [id, { id, values: [1, 2], metadata: { text: `t-${id}`, page: Number(id.split('-').pop()) + 1 } }]));
    const deleted = [];
    return {
        store, deleted,
        async listPaginated({ prefix = '', limit, paginationToken }) {
            const all = [...store.keys()].filter((id) => id.startsWith(prefix)).sort();
            const start = Number(paginationToken || 0);
            const page = all.slice(start, start + limit);
            return { vectors: page.map((id) => ({ id })), pagination: start + limit < all.length ? { next: String(start + limit) } : undefined };
        },
        async fetch(batch) { return { records: Object.fromEntries(batch.map((id) => [id, store.get(id)])) }; },
        async deleteMany(batch) { deleted.push(...batch); batch.forEach((id) => store.delete(id)); },
    };
}

test('vector helpers only touch one document, in chunk order, across pages', async () => {
    const ids = [
        ...Array.from({ length: 150 }, (_, i) => `doc1-${i}`),
        'doc10-0', 'doc10-1', // prefix "doc1-" must not match "doc10-"
    ];
    const ns = fakeNamespace(ids);
    const listed = await listDocumentVectorIds(ns, 'doc1');
    assert.equal(listed.length, 150);
    assert.equal(listed[2], 'doc1-2');
    assert.equal(listed[10], 'doc1-10');

    const chunks = await fetchDocumentChunks(ns, 'doc1');
    assert.equal(chunks[11].text, 't-doc1-11');

    assert.equal(await deleteDocumentVectors(ns, 'doc1'), 150);
    assert.deepEqual([...ns.store.keys()], ['doc10-0', 'doc10-1']);
});

// --------------------------------------------------------------- migration

test('migration copies legacy indexes into namespaces and deletes only verified ones', async (t) => {
    const legacy = { 'rag-aaaaaaaaaaaa': fakeNamespace(['p1-0', 'p1-1']), 'rag-bbbbbbbbbbbb': fakeNamespace(['p2-0']) };
    const shared = new Map();
    const deletedIndexes = [];
    const pinecone = {
        async listIndexes() { return { indexes: [{ name: 'rag-shared' }, { name: 'other-index' }, ...Object.keys(legacy).map((name) => ({ name }))] }; },
        async describeIndex() { return { dimension: (await import('../src/config.js')).EMBEDDING_DIMENSION, metric: 'cosine' }; },
        async createIndex() {},
        async deleteIndex(name) { deletedIndexes.push(name); },
        Index(name) {
            if (legacy[name]) return legacy[name];
            return {
                namespace: (ns) => ({ async upsert(records) { for (const r of records) shared.set(`${ns}/${r.id}`, r); } }),
                async describeIndexStats() {
                    const namespaces = {};
                    for (const key of shared.keys()) {
                        const ns = key.split('/')[0];
                        namespaces[ns] = { recordCount: (namespaces[ns]?.recordCount || 0) + 1 };
                    }
                    return { namespaces };
                },
            };
        },
    };
    const original = process.env.PINECONE_INDEX_NAME;
    process.env.PINECONE_INDEX_NAME = 'rag-shared';
    t.after(() => { if (original === undefined) delete process.env.PINECONE_INDEX_NAME; else process.env.PINECONE_INDEX_NAME = original; });

    const dry = await migrateToSharedIndex({ pinecone, dryRun: true, log: () => {} });
    assert.equal(dry.length, 2);
    assert.equal(shared.size, 0);

    const results = await migrateToSharedIndex({ pinecone, deleteOld: true, log: () => {} });
    assert.deepEqual(results.map((r) => [r.index, r.copied, r.verified, r.deleted]), [
        ['rag-aaaaaaaaaaaa', 2, true, true],
        ['rag-bbbbbbbbbbbb', 1, true, true],
    ]);
    assert.ok(shared.has('rag-aaaaaaaaaaaa/p1-1'));
    assert.deepEqual(shared.get('rag-bbbbbbbbbbbb/p2-0').metadata, { text: 't-p2-0', page: 1 });
    assert.deepEqual(deletedIndexes, ['rag-aaaaaaaaaaaa', 'rag-bbbbbbbbbbbb']);
    assert.deepEqual(parseMigrateArgs(['--dry-run']), { dryRun: true, deleteOld: false, help: false });
});
