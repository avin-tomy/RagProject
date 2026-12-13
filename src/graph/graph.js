import neo4j from 'neo4j-driver';
import { GRAPH_MAX_NODES, GRAPH_MAX_RELATIONSHIPS } from '../config.js';

export const ENTITY_SEARCH_INDEX = 'entity_search';

let driver = null;

export async function initGraph(uri, username, password) {
    if (!uri) return null;
    const d = neo4j.driver(uri, neo4j.auth.basic(username, password), {
        connectionTimeout: 15000,
        connectionAcquisitionTimeout: 20000,
    });
    try {
        await d.verifyConnectivity();
    } catch (err) {
        console.warn('Neo4j connectivity check failed:', err.message);
        try { await d.close(); } catch { /* ignore */ }
        driver = null;
        return null;
    }
    driver = d;
    return driver;
}

export function getDriver() {
    return driver;
}

export async function closeGraph() {
    if (keepAliveTimer) clearInterval(keepAliveTimer);
    keepAliveTimer = null;
    if (driver) await driver.close();
    driver = null;
}

// ---------- Connection management ----------
//
// Neo4j is connected lazily and reconnected automatically: if the database is
// unreachable at startup (e.g. a paused Aura Free instance) or drops later,
// the next graph job, upload or question tries again instead of graph
// features staying off until the server restarts.

const RECONNECT_COOLDOWN_MS = 30 * 1000;
let connectConfig = null;
let lastAttempt = 0;
let connecting = null;
let keepAliveTimer = null;

export function configureGraph({ uri, username, password } = {}) {
    connectConfig = uri ? { uri, username, password } : null;
}

/** Whether Neo4j credentials are configured at all (NEO4J_URI etc.). */
export function isGraphConfigured() {
    return Boolean(connectConfig);
}

/**
 * Return a connected driver, connecting if needed. Attempts are rate-limited
 * (unless `force`) so an unreachable database does not slow every request.
 */
export async function ensureGraphConnected({ force = false } = {}) {
    if (driver) return driver;
    if (!connectConfig) return null;
    if (connecting) return connecting;
    if (!force && Date.now() - lastAttempt < RECONNECT_COOLDOWN_MS) return null;
    lastAttempt = Date.now();
    connecting = (async () => {
        const d = await initGraph(connectConfig.uri, connectConfig.username, connectConfig.password);
        if (!d) return null;
        const s = d.session();
        try { await ensureGraphSchema(s); } finally { await s.close(); }
        console.log('Connected to Neo4j');
        return d;
    })().catch((err) => {
        console.warn('Neo4j connection failed:', err.message);
        return null;
    }).finally(() => { connecting = null; });
    return connecting;
}

/** Errors that mean the database is unreachable (retry later), not a bad query. */
export function isGraphUnavailableError(err) {
    const text = `${err?.code || ''} ${err?.message || ''}`;
    return /ServiceUnavailable|SessionExpired|Could not perform discovery|No routing servers|ECONNREFUSED|ETIMEDOUT|ENOTFOUND|Connection was closed|Failed to connect/i.test(text);
}

/** Drop a broken driver so the next ensureGraphConnected() reconnects. */
export async function markGraphUnavailable() {
    const d = driver;
    driver = null;
    lastAttempt = 0;
    if (d) { try { await d.close(); } catch { /* ignore */ } }
}

/**
 * Run a tiny query periodically. Keeps the connection healthy, reconnects
 * after outages, and counts as activity for hosted instances that pause
 * when idle (such as Neo4j Aura Free).
 */
export function startKeepAlive(intervalMs = 6 * 60 * 60 * 1000) {
    if (keepAliveTimer || !connectConfig) return;
    keepAliveTimer = setInterval(async () => {
        const d = await ensureGraphConnected({ force: true });
        if (!d) return;
        try {
            await d.executeQuery('RETURN 1');
        } catch (err) {
            console.warn('Neo4j keep-alive failed:', err.message);
            if (isGraphUnavailableError(err)) await markGraphUnavailable();
        }
    }, intervalMs);
    keepAliveTimer.unref?.();
}

export async function ensureGraphSchema(session) {
    const constraints = [
        'CREATE CONSTRAINT document_unique IF NOT EXISTS FOR (d:Document) REQUIRE (d.indexName, d.name) IS UNIQUE',
        'CREATE CONSTRAINT chunk_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE (c.indexName, c.id) IS UNIQUE',
        'CREATE CONSTRAINT entity_unique IF NOT EXISTS FOR (e:Entity) REQUIRE (e.indexName, e.name, e.type) IS UNIQUE',
    ];
    for (const c of constraints) {
        try { await session.run(c); } catch (e) { /* ignore already exists */ }
    }
    const indexes = [
        'CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.type)',
        'CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)',
        'CREATE INDEX entity_index IF NOT EXISTS FOR (e:Entity) ON (e.indexName)',
        'CREATE INDEX chunk_index IF NOT EXISTS FOR (c:Chunk) ON (c.indexName, c.id)',
        // Fuzzy entity lookup by name or alias, used to link the entities in a
        // question to graph nodes ("RHFL", "Repco Home Finance", "Repco HFL").
        `CREATE FULLTEXT INDEX ${ENTITY_SEARCH_INDEX} IF NOT EXISTS FOR (e:Entity) ON EACH [e.name, e.aliasText]`,
    ];
    for (const i of indexes) {
        try { await session.run(i); } catch (e) { /* ignore */ }
    }
}

export async function clearGraph(indexName) {
    if (!driver) return;
    const session = driver.session();
    try {
        await session.run('MATCH (n {indexName: $indexName}) DETACH DELETE n', { indexName });
    } finally {
        await session.close();
    }
}

export async function upsertDocument(indexName, name, pageCount, documentId) {
    if (!driver) return;
    const session = driver.session();
    try {
        await session.run(
            `MERGE (d:Document {indexName: $indexName, name: $name})
             SET d.pageCount = $pageCount, d.documentId = $documentId, d.updatedAt = datetime()`,
            { indexName, name, pageCount, documentId: documentId || '' }
        );
    } finally {
        await session.close();
    }
}

export async function batchUpsertChunks(indexName, docName, chunks) {
    if (!driver || !chunks.length) return;
    const session = driver.session();
    try {
        await session.run(
            `UNWIND $rows AS row
             MERGE (c:Chunk {indexName: $indexName, id: row.id})
             SET c.text = row.text, c.page = row.page, c.pageEnd = row.pageEnd, c.index = row.idx, c.documentId = row.documentId
             WITH c, row
             MATCH (d:Document {indexName: $indexName, name: $docName})
             MERGE (c)-[:PART_OF]->(d)`,
            {
                indexName,
                docName,
                rows: chunks.map((gc, i) => ({
                    id: gc.id,
                    text: gc.text,
                    page: gc.page,
                    pageEnd: gc.pageEnd ?? null,
                    idx: gc.index,
                    documentId: gc.documentId || '',
                })),
            }
        );
    } finally {
        await session.close();
    }
}

export async function clearGraphDocument(indexName, documentId) {
    if (!driver) return;
    const session = driver.session();
    try {
        // Delete RELATES_TO edges scoped to this document
        await session.run(
            `MATCH ()-[r:RELATES_TO {documentId: $documentId}]-() DELETE r`,
            { documentId }
        );
        // Delete chunks (and their MENTIONS edges via DETACH)
        await session.run(
            `MATCH (c:Chunk {indexName: $indexName, documentId: $documentId}) DETACH DELETE c`,
            { indexName, documentId }
        );
        // Delete document node if no remaining chunks reference it
        await session.run(
            `MATCH (d:Document {indexName: $indexName, documentId: $documentId})
             WHERE NOT EXISTS { MATCH (c:Chunk {indexName: $indexName, documentId: $documentId}) }
             DELETE d`,
            { indexName, documentId }
        );
        // Remove entities that are no longer mentioned by any remaining chunk.
        await session.run(
            `MATCH (e:Entity {indexName: $indexName})
             WHERE NOT EXISTS { MATCH (:Chunk {indexName: $indexName})-[:MENTIONS]->(e) }
             DETACH DELETE e`,
            { indexName }
        );
    } finally {
        await session.close();
    }
}

export const GRAPH_QUERY_TIMEOUT_MS = 15000;

// Convert Neo4j values (Integers, Nodes, Relationships, Paths, nested
// lists/maps) into plain JSON-friendly values.
export function toPlain(v) {
    if (v == null) return v;
    if (neo4j.isInt(v)) return v.toNumber();
    if (Array.isArray(v)) return v.map(toPlain);
    if (typeof v !== 'object') return v;
    if (v.segments && v.start && v.end) {
        return v.segments.map((s) => ({
            from: toPlain(s.start.properties?.name),
            relation: toPlain(s.relationship.properties?.type ?? s.relationship.type),
            to: toPlain(s.end.properties?.name),
        }));
    }
    if (v.properties && (v.labels || v.type)) return toPlain(v.properties);
    const out = {};
    for (const [k, val] of Object.entries(v)) out[k] = toPlain(val);
    return out;
}

/**
 * Run a parameterized query in a READ transaction (writes are rejected by the
 * server, not by a keyword regex) with a timeout. `indexName` is always bound.
 * Only call this with Cypher written in this codebase — never with
 * model-generated Cypher, which cannot be tenant-scoped safely.
 */
export async function queryGraph(indexName, cypher, params = {}) {
    if (!driver) return { records: [], summary: 'Graph not configured' };
    const session = driver.session({ defaultAccessMode: neo4j.session.READ });
    try {
        const result = await session.executeRead(
            (tx) => tx.run(cypher, { ...params, indexName }),
            { timeout: GRAPH_QUERY_TIMEOUT_MS }
        );
        const records = result.records.map((r) => {
            const obj = {};
            r.keys.forEach((k) => { obj[k] = toPlain(r.get(k)); });
            return obj;
        });
        return { records, count: records.length };
    } finally {
        await session.close();
    }
}

export async function listDocuments(indexName, documentIds = null) {
    if (!driver) return [];
    const session = driver.session({ defaultAccessMode: neo4j.session.READ });
    try {
        const r = await session.run(
            `MATCH (d:Document {indexName: $indexName})
             WHERE $docIds IS NULL OR d.documentId IN $docIds
             RETURN d.name AS name, d.documentId AS documentId, d.pageCount AS pageCount`,
            { indexName, docIds: documentIds }
        );
        return r.records.map((rec) => ({
            name: rec.get('name'),
            documentId: rec.get('documentId'),
            pageCount: neo4j.isInt(rec.get('pageCount')) ? rec.get('pageCount').toNumber() : rec.get('pageCount'),
        }));
    } finally {
        await session.close();
    }
}

export async function findSharedEntities(indexName, documentIds = null) {
    if (!driver) return [];
    const session = driver.session({ defaultAccessMode: neo4j.session.READ });
    try {
        const r = await session.run(
            `MATCH (c:Chunk {indexName: $indexName})-[:MENTIONS]->(e:Entity {indexName: $indexName})
             WHERE $docIds IS NULL OR c.documentId IN $docIds
             WITH e, collect(DISTINCT c.documentId) AS docs
             WHERE size(docs) > 1
             RETURN e.name AS name, e.type AS type, docs
             ORDER BY size(docs) DESC
             LIMIT 40`,
            { indexName, docIds: documentIds }
        );
        return r.records.map((rec) => ({
            name: rec.get('name'),
            type: rec.get('type'),
            docCount: rec.get('docs').length,
            docs: rec.get('docs'),
        }));
    } finally {
        await session.close();
    }
}
/**
 * Whether the database has room for another graph. Neo4j Aura has hard
 * node/relationship limits per instance; all users share one instance.
 */
export async function checkCapacity({
    maxNodes = GRAPH_MAX_NODES,
    maxRelationships = GRAPH_MAX_RELATIONSHIPS,
} = {}) {
    if (!driver) return { ok: false, message: 'Neo4j is not configured' };
    const session = driver.session({ defaultAccessMode: neo4j.session.READ });
    try {
        const nodes = toPlain((await session.run('MATCH (n) RETURN count(n) AS c')).records[0].get('c'));
        const relationships = toPlain((await session.run('MATCH ()-[r]->() RETURN count(r) AS c')).records[0].get('c'));
        const ok = nodes < maxNodes && relationships < maxRelationships;
        return {
            ok,
            nodes,
            relationships,
            message: ok ? '' :
                `Knowledge graph storage is full (${nodes} nodes, ${relationships} relationships; ` +
                `limits ${maxNodes}/${maxRelationships}). The PDF is still searchable without a graph.`,
        };
    } finally {
        await session.close();
    }
}

// Existing entity names/types/aliases in this index, used to merge new
// mentions with entities extracted from other documents.
export async function listEntityKeys(indexName) {
    if (!driver) return [];
    const session = driver.session({ defaultAccessMode: neo4j.session.READ });
    try {
        const r = await session.run(
            'MATCH (e:Entity {indexName: $indexName}) RETURN e.name AS name, e.type AS type, coalesce(e.aliases, []) AS aliases',
            { indexName }
        );
        return r.records.map((rec) => ({ name: rec.get('name'), type: rec.get('type'), aliases: rec.get('aliases') }));
    } finally {
        await session.close();
    }
}

const LUCENE_SPECIAL = /[+\-&|!(){}\[\]^"~*?:\\/]/g;

/** Lucene query for fuzzy entity lookup: exact phrase boosted, then fuzzy terms. */
export function entitySearchQuery(mention) {
    const terms = String(mention || '').replace(LUCENE_SPECIAL, ' ').split(/\s+/).filter(Boolean).slice(0, 8);
    if (terms.length === 0) return '';
    const phrase = `"${terms.join(' ')}"^4`;
    const fuzzy = terms.map((t) => (t.length >= 5 ? `${t}~1` : t)).join(' AND ');
    return `${phrase} OR (${fuzzy})`;
}

/**
 * Link a mention from a question ("RHFL", "repco home finance", "the rating
 * agency ICRA") to entity nodes. Exact name/alias matches come first, then
 * fuzzy full-text matches. Only entities mentioned by the allowed documents
 * are returned.
 *
 * @returns {Promise<Array<{ name: string, type: string, score: number }>>}
 */
export async function linkEntities(indexName, mention, { documentIds = null, limit = 3 } = {}) {
    if (!driver) return [];
    const m = String(mention || '').trim();
    if (!m) return [];
    const params = { m, docIds: documentIds, limit: neo4j.int(limit) };
    const inScope = `($docIds IS NULL OR EXISTS { MATCH (c:Chunk {indexName: $indexName})-[:MENTIONS]->(e) WHERE c.documentId IN $docIds })`;

    const exact = await queryGraph(indexName,
        `MATCH (e:Entity {indexName: $indexName})
         WHERE (toLower(e.name) = toLower($m) OR any(a IN coalesce(e.aliases, []) WHERE toLower(a) = toLower($m)))
           AND ${inScope}
         RETURN e.name AS name, e.type AS type, 100.0 AS score
         LIMIT $limit`,
        params);
    const results = [...exact.records];

    if (results.length < limit) {
        let fuzzy;
        try {
            fuzzy = await queryGraph(indexName,
                `CALL db.index.fulltext.queryNodes('${ENTITY_SEARCH_INDEX}', $q) YIELD node AS e, score
                 WHERE e.indexName = $indexName AND ${inScope}
                 RETURN e.name AS name, e.type AS type, score
                 LIMIT $limit`,
                { ...params, q: entitySearchQuery(m) });
        } catch {
            // Full-text index missing (older database): substring match.
            fuzzy = await queryGraph(indexName,
                `MATCH (e:Entity {indexName: $indexName})
                 WHERE (toLower(e.name) CONTAINS toLower($m) OR any(a IN coalesce(e.aliases, []) WHERE toLower(a) CONTAINS toLower($m)))
                   AND ${inScope}
                 RETURN e.name AS name, e.type AS type, 1.0 AS score
                 LIMIT $limit`,
                params);
        }
        for (const r of fuzzy.records) {
            if (!results.some((x) => x.name === r.name && x.type === r.type)) results.push(r);
        }
    }
    return results.slice(0, limit);
}

/** Chunk passages by id (for relation evidence). */
export async function getChunksByIds(indexName, ids) {
    if (!driver || !ids?.length) return [];
    const res = await queryGraph(indexName,
        `MATCH (c:Chunk {indexName: $indexName}) WHERE c.id IN $ids
         RETURN c.id AS id, c.documentId AS documentId, c.page AS page, c.pageEnd AS pageEnd, c.text AS text, c.index AS idx`,
        { ids });
    const order = new Map(ids.map((id, i) => [id, i]));
    return res.records.sort((a, b) => order.get(a.id) - order.get(b.id));
}

export async function getGraphStats(indexName) {
    if (!driver) return null;
    const session = driver.session();
    try {
        const r = await session.run(
            `MATCH (n {indexName: $indexName}) RETURN labels(n)[0] AS label, count(n) AS c`,
            { indexName }
        );
        const stats = {};
        r.records.forEach((rec) => {
            const c = rec.get('c');
            stats[rec.get('label')] = neo4j.isInt(c) ? c.toNumber() : Number(c);
        });
        return stats;
    } finally {
        await session.close();
    }
}
// ---------- Batch helpers for faster graph building ----------

function mergeEntityRows(entities) {
    const byKey = new Map();
    for (const e of entities) {
        if (!e?.name || !e?.type) continue;
        const key = `${e.name}||${e.type}`;
        if (!byKey.has(key)) byKey.set(key, { name: e.name, type: e.type, description: '', aliases: [] });
        const row = byKey.get(key);
        if (!row.description && e.description) row.description = e.description;
        for (const a of e.aliases || []) {
            if (a && a !== e.name && !row.aliases.includes(a)) row.aliases.push(a);
        }
    }
    return [...byKey.values()];
}

// Shared Cypher: merge alias lists without duplicates (no APOC needed) and
// keep a flat aliasText for the full-text index.
const ENTITY_UPSERT = `
    UNWIND $rows AS row
    MERGE (e:Entity {indexName: $indexName, name: row.name, type: row.type})
    SET e.description = COALESCE(NULLIF(row.description, ''), e.description)
    SET e.aliases = reduce(acc = [], a IN coalesce(e.aliases, []) + coalesce(row.aliases, []) |
        CASE WHEN a IN acc OR a = e.name THEN acc ELSE acc + a END)
    SET e.aliasText = reduce(t = '', a IN e.aliases | t + ' ' + a)`;

export async function batchUpsertEntities(indexName, entities) {
    if (!driver || !entities.length) return;
    const rows = mergeEntityRows(entities);
    if (!rows.length) return;
    const session = driver.session();
    try {
        await session.run(ENTITY_UPSERT, { indexName, rows });
    } finally {
        await session.close();
    }
}

export async function batchLinkChunkEntities(indexName, links) {
    if (!driver || !links.length) return;
    const seen = new Set();
    const unique = [];
    for (const l of links) {
        if (!l?.chunkId || !l?.name || !l?.type) continue;
        const key = `${l.chunkId}||${l.name}||${l.type}`;
        if (seen.has(key)) continue;
        seen.add(key);
        unique.push({ chunkId: l.chunkId, name: l.name, type: l.type });
    }
    if (!unique.length) return;
    const session = driver.session();
    try {
        await session.run(
            `UNWIND $rows AS row
             MATCH (c:Chunk {indexName: $indexName, id: row.chunkId})
             MATCH (e:Entity {indexName: $indexName, name: row.name, type: row.type})
             MERGE (c)-[:MENTIONS]->(e)`,
            { indexName, rows: unique }
        );
    } finally {
        await session.close();
    }
}

/**
 * Write relations with their provenance: evidence quotes, source chunk ids and
 * pages, so a relationship answer can cite every hop.
 */
export async function batchUpsertRelations(indexName, relations, documentId) {
    if (!driver || !relations.length) return;
    const seen = new Set();
    const unique = [];
    for (const r of relations) {
        if (!r?.from || !r?.to || !r?.type) continue;
        const key = `${r.from}||${r.fromType}||${r.to}||${r.toType}||${r.type}`;
        if (seen.has(key)) continue;
        seen.add(key);
        unique.push({
            from: r.from, fromType: r.fromType, to: r.to, toType: r.toType, type: r.type,
            evidence: r.evidence || (r.evidences || [])[0] || '',
            evidences: r.evidences || (r.evidence ? [r.evidence] : []),
            chunkIds: r.chunkIds || [],
            pages: r.pages || [],
            weight: r.weight || 1,
        });
    }
    if (!unique.length) return;
    const session = driver.session();
    try {
        const endpoints = mergeEntityRows(unique.flatMap((r) => [
            { name: r.from, type: r.fromType },
            { name: r.to, type: r.toType },
        ]));
        await session.run(ENTITY_UPSERT, { indexName, rows: endpoints });
        await session.run(
            `UNWIND $rows AS row
             MATCH (a:Entity {indexName: $indexName, name: row.from, type: row.fromType})
             MATCH (b:Entity {indexName: $indexName, name: row.to, type: row.toType})
             MERGE (a)-[r:RELATES_TO {type: row.type, documentId: $documentId}]->(b)
             SET r.evidence = row.evidence,
                 r.evidences = row.evidences,
                 r.chunkIds = row.chunkIds,
                 r.pages = row.pages,
                 r.weight = row.weight`,
            { indexName, rows: unique, documentId: documentId || '' }
        );
    } finally {
        await session.close();
    }
}
