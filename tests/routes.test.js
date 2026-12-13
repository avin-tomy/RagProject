// HTTP-level tests of the API routes: authentication, input validation, rate
// limits and — most importantly — that a user can only reach their own PDFs.
// MongoDB model methods are stubbed in memory; no database is needed.
import test from 'node:test';
import assert from 'node:assert/strict';
import express from 'express';
import jwt from 'jsonwebtoken';

process.env.JWT_SECRET = 'test-secret-that-is-at-least-32-characters-long';

const { User } = await import('../src/models/User.js');
const { Pdf } = await import('../src/models/Pdf.js');
const { createAuthRouter } = await import('../src/routes/auth.js');
const { createPdfRouter } = await import('../src/routes/pdfs.js');
const { documentScope } = await import('../src/routes/query.js');
const { rateLimit } = await import('../src/middleware/rateLimit.js');

const ALICE = '64b000000000000000000001';
const BOB = '64b000000000000000000002';
const ALICE_PDF = '64b0000000000000000000a1';
const BOB_PDF = '64b0000000000000000000b1';

const tokenFor = (id, opts = {}) => jwt.sign({ id, email: `${id}@example.com` }, process.env.JWT_SECRET, { expiresIn: '1h', ...opts });

// In-memory "collection" of PDFs that honours the { _id, userId } filters the routes use.
const pdfRows = [
    { _id: ALICE_PDF, userId: ALICE, originalName: 'alice.pdf', status: 'indexed', size: 10, storedPath: '/nowhere', tenantKey: 'rag-alice' },
    { _id: BOB_PDF, userId: BOB, originalName: 'bob.pdf', status: 'indexed', size: 10, storedPath: '/nowhere', tenantKey: 'rag-bob' },
];
const matches = (row, filter) => Object.entries(filter).every(([k, v]) => String(row[k]) === String(v));
const query = (result) => ({ lean: async () => result, sort() { return this; }, select() { return this; }, then: (r) => r(result) });

function stub(t, target, name, fn) {
    const had = Object.prototype.hasOwnProperty.call(target, name);
    const original = target[name];
    target[name] = fn;
    t.after(() => { if (had) target[name] = original; else delete target[name]; });
}

function stubPdfs(t, calls = []) {
    stub(t, Pdf, 'findOne', (filter) => { calls.push(['findOne', filter]); return query(pdfRows.find((r) => matches(r, filter)) || null); });
    stub(t, Pdf, 'find', (filter) => { calls.push(['find', filter]); return query(pdfRows.filter((r) => matches(r, filter))); });
    stub(t, Pdf, 'deleteOne', async (filter) => { calls.push(['deleteOne', filter]); return { deletedCount: 1 }; });
    stub(t, Pdf, 'updateOne', async (filter) => { calls.push(['updateOne', filter]); return {}; });
    return calls;
}

async function startApp(t) {
    const jobs = {
        cleaned: [],
        enqueueIndex() {}, enqueueGraph() {},
        queuePosition: () => 0,
        fileExists: () => false,
        async cleanupDocument(pdf) { this.cleaned.push(String(pdf._id)); },
    };
    const app = express();
    app.use(express.json());
    app.use('/api/auth', createAuthRouter());
    app.use('/api/pdfs', createPdfRouter({ jobs, uploadsDir: '/tmp' }));
    const server = await new Promise((resolve) => { const s = app.listen(0, () => resolve(s)); });
    t.after(() => new Promise((resolve) => server.close(resolve)));
    const base = `http://127.0.0.1:${server.address().port}`;
    const call = async (method, path, { token, body } = {}) => {
        const res = await fetch(base + path, {
            method,
            headers: { 'Content-Type': 'application/json', ...(token ? { Authorization: `Bearer ${token}` } : {}) },
            body: body === undefined ? undefined : JSON.stringify(body),
        });
        return { status: res.status, body: await res.json().catch(() => ({})) };
    };
    return { call, jobs };
}

function quiet(t) {
    const original = console.error;
    console.error = () => {};
    t.after(() => { console.error = original; });
}

// ------------------------------------------------------------ tenant isolation

test('a user can never delete, rebuild or retry another user\'s PDF', async (t) => {
    const calls = stubPdfs(t);
    const { call, jobs } = await startApp(t);
    const alice = tokenFor(ALICE);

    for (const [method, path] of [
        ['DELETE', `/api/pdfs/${BOB_PDF}`],
        ['POST', `/api/pdfs/${BOB_PDF}/build-graph`],
        ['POST', `/api/pdfs/${BOB_PDF}/retry`],
    ]) {
        const res = await call(method, path, { token: alice });
        assert.equal(res.status, 404, `${method} ${path}`);
    }
    assert.deepEqual(jobs.cleaned, []);
    assert.ok(calls.filter(([op]) => op === 'findOne').every(([, f]) => String(f.userId) === ALICE));

    // Her own PDF is deleted normally.
    assert.equal((await call('DELETE', `/api/pdfs/${ALICE_PDF}`, { token: alice })).status, 200);
    assert.deepEqual(jobs.cleaned, [ALICE_PDF]);
});

test('the PDF list only contains the user\'s own PDFs', async (t) => {
    stubPdfs(t);
    const { call } = await startApp(t);
    const res = await call('GET', '/api/pdfs', { token: tokenFor(BOB) });
    assert.equal(res.status, 200);
    assert.deepEqual(res.body.pdfs.map((p) => p.name), ['bob.pdf']);
});

test('questions only reach the user\'s own indexed documents, whatever ids are sent', () => {
    const own = [
        { _id: 'a1', displayName: 'one.pdf', status: 'indexed' },
        { _id: 'a2', displayName: 'two.pdf', status: 'indexed' },
        { _id: 'a3', displayName: 'three.pdf', status: 'queued' },
    ];
    const all = documentScope(own, undefined);
    assert.deepEqual(all.queryable.map((d) => d.documentId), ['a1', 'a2']);
    assert.deepEqual(all.documents.map((d) => d.documentId), ['a1', 'a2']);

    assert.deepEqual(documentScope(own, ['a2']).documents.map((d) => d.documentId), ['a2']);
    // Another user's id (or a not-yet-indexed one) is ignored, never added.
    assert.deepEqual(documentScope(own, ['b1', 'a3']).documents.map((d) => d.documentId), ['a1', 'a2']);
    assert.deepEqual(documentScope(own, 'a1').documents.map((d) => d.documentId), ['a1', 'a2']);
});

// --------------------------------------------------------------- auth checks

test('requests without a valid, unexpired token are rejected', async (t) => {
    stubPdfs(t);
    const { call } = await startApp(t);
    assert.equal((await call('GET', '/api/pdfs')).status, 401);
    assert.equal((await call('GET', '/api/pdfs', { token: 'garbage' })).status, 401);
    const expired = tokenFor(ALICE, { expiresIn: -10 });
    assert.equal((await call('GET', '/api/pdfs', { token: expired })).status, 401);
    const forged = jwt.sign({ id: ALICE }, 'a-different-secret-of-at-least-32-chars!!');
    assert.equal((await call('GET', '/api/pdfs', { token: forged })).status, 401);
});

test('malformed PDF ids are 404s, not server errors', async (t) => {
    stubPdfs(t);
    const { call } = await startApp(t);
    assert.equal((await call('DELETE', '/api/pdfs/not-an-id', { token: tokenFor(ALICE) })).status, 404);
});

test('signup validates its input before touching the database', async (t) => {
    stub(t, User, 'exists', async () => { throw new Error('database must not be reached'); });
    const { call } = await startApp(t);
    const cases = [
        [{ name: 'A', email: 'a@example.com' }, /required/],
        [{ name: 'A', email: ['a@example.com'], password: 'password123' }, /required/],
        [{ name: 'A', email: 'not-an-email', password: 'password123' }, /valid email/],
        [{ name: 'A', email: 'a@example.com', password: 'short' }, /at least 8/],
    ];
    for (const [body, error] of cases) {
        const res = await call('POST', '/api/auth/signup', { body });
        assert.equal(res.status, 400, JSON.stringify(body));
        assert.match(res.body.error, error);
    }
});

test('a duplicate signup race returns 409, not a database error', async (t) => {
    quiet(t);
    stub(t, User, 'exists', async () => null);
    stub(t, User, 'create', async () => { throw Object.assign(new Error('E11000 duplicate key'), { code: 11000 }); });
    const { call } = await startApp(t);
    const res = await call('POST', '/api/auth/signup', { body: { name: 'A', email: 'a@example.com', password: 'password123' } });
    assert.equal(res.status, 409);
    assert.doesNotMatch(res.body.error, /E11000/);
});

test('login is rate limited per IP address', async (t) => {
    stub(t, User, 'findOne', async () => null);
    const { call } = await startApp(t);
    const statuses = [];
    for (let i = 0; i < 22; i++) {
        statuses.push((await call('POST', '/api/auth/login', { body: { email: 'x@example.com', password: 'wrong-password' } })).status);
    }
    assert.ok(statuses.slice(0, 20).every((s) => s === 401));
    assert.deepEqual(statuses.slice(20), [429, 429]);
});

// --------------------------------------------------------------- rate limiter

test('rateLimit allows max requests per window, per key, then resets', () => {
    let now = 0;
    const limiter = rateLimit({ windowMs: 1000, max: 2, key: (req) => req.user, now: () => now });
    const hit = (user) => {
        let status = 200;
        let headers = {};
        const res = { set: (k, v) => { headers[k] = v; }, status(code) { status = code; return this; }, json() { return this; } };
        let passed = false;
        limiter({ user }, res, () => { passed = true; });
        return passed ? 200 : { status, retryAfter: headers['Retry-After'] };
    };
    assert.equal(hit('a'), 200);
    assert.equal(hit('a'), 200);
    assert.deepEqual(hit('a'), { status: 429, retryAfter: '1' });
    assert.equal(hit('b'), 200, 'other users have their own budget');
    now = 1001;
    assert.equal(hit('a'), 200, 'the window resets');
});
