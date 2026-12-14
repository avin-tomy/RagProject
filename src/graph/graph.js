import neo4j from 'neo4j-driver';
import { GRAPH_MAX_NODES, GRAPH_MAX_RELATIONSHIPS } from '../config.js';
import { logger } from '../utils/logger.js';

// Data model (all nodes carry `indexName` = the owner's tenant key, so one
// database holds every user's graph):
//   (:Document {documentId})<-[:PART_OF]-(:Chunk {id: "<documentId>-<n>"})
//   (:Chunk)-[:MENTIONS]->(:Entity {name, type, aliases})
//   (:Entity)-[:RELATES_TO {type, documentId, evidence, chunkIds, pages, dates, details}]->(:Entity)

export const ENTITY_SEARCH_INDEX = 'entity_search';
export const GRAPH_QUERY_TIMEOUT_MS = 15000;

let driver = null;

export function getDriver() {
    return driver;
}

/** Run one query in its own transaction (READ transactions reject writes). */
async function run(cypher, params = {}, { read = false, timeout } = {}) {
    const result = await driver.executeQuery(cypher, params, {
        routing: read ? neo4j.routing.READ : neo4j.routing.WRITE,
        ...(timeout ? { transactionConfig: { timeout } } : {}),
    });
    return result.records;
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

async function connect({ uri, username, password }) {
    const d = neo4j.driver(uri, neo4j.auth.basic(username, password), {
        connectionTimeout: 15000,
        connectionAcquisitionTimeout: 20000,
    });
    try {
        await d.verifyConnectivity();
    } catch (err) {
        logger.warn('Neo4j connectivity check failed:', err.message);
        await d.close().catch(() => {});
        return null;
    }
    return d;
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
        const d = await connect(connectConfig);
        if (!d) return null;
        driver = d;
        await ensureGraphSchema();
        logger.info('Connected to Neo4j');
        return d;
    })().catch((err) => {
        logger.warn('Neo4j connection failed:', err.message);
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
    if (d) await d.close().catch(() => {});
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
            logger.warn('Neo4j keep-alive failed:', err.message);
            if (isGraphUnavailableError(err)) await markGraphUnavailable();
        }
    }, intervalMs);
    keepAliveTimer.unref?.();
}

export async function closeGraph() {
    if (keepAliveTimer) clearInterval(keepAliveTimer);
    keepAliveTimer = null;
    if (driver) await driver.close();
    driver = null;
}

const SCHEMA = [
    // Documents used to be keyed by stored file name; they are keyed by id now.
    'DROP CONSTRAINT document_unique IF EXISTS',
    'CREATE CONSTRAINT document_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE (d.indexName, d.documentId) IS UNIQUE',
    'CREATE CONSTRAINT chunk_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE (c.indexName, c.id) IS UNIQUE',
    'CREATE CONSTRAINT entity_unique IF NOT EXISTS FOR (e:Entity) REQUIRE (e.indexName, e.name, e.type) IS UNIQUE',
    'CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.type)',
    'CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)',
    'CREATE INDEX entity_index IF NOT EXISTS FOR (e:Entity) ON (e.indexName)',
    'CREATE INDEX chunk_document IF NOT EXISTS FOR (c:Chunk) ON (c.indexName, c.documentId)',
    'CREATE INDEX relation_document IF NOT EXISTS FOR ()-[r:RELATES_TO]-() ON (r.documentId)',
    // Every relation is a RELATES_TO edge whose label is in `type`; family
    // and relation-type filters read it on every edge without this index.
    'CREATE INDEX relation_type IF NOT EXISTS FOR ()-[r:RELATES_TO]-() ON (r.type)',
    // Case-insensitive exact entity lookup (nameKey = lower-case name).
    'CREATE INDEX entity_name_key IF NOT EXISTS FOR (e:Entity) ON (e.indexName, e.nameKey)',
    // Fuzzy entity lookup by name or alias, used to link the entities in a
    // question to graph nodes (abbreviations, short names, typos).
    `CREATE FULLTEXT INDEX ${ENTITY_SEARCH_INDEX} IF NOT EXISTS FOR (e:Entity) ON EACH [e.name, e.aliasText]`,
];

// Separates the document id from the alias in Entity.aliasSources entries
// ("<documentId><SEP><alias>"); it never occurs in either.
const ALIAS_SEP = '\u001f';

// Recompute an entity's aliases from aliasSources (which document added
// which alias), with lower-case keys for exact lookup and flat text for the
// full-text index. Expects `e` and $sep in scope.
const DERIVE_ALIASES = `
    WITH e, reduce(acc = [], a IN [s IN coalesce(e.aliasSources, []) | split(s, $sep)[1]] |
        CASE WHEN a IS NULL OR a = '' OR toLower(a) = toLower(e.name) OR a IN acc THEN acc ELSE acc + a END) AS aliases
    SET e.aliases = aliases,
        e.aliasKeys = [a IN aliases | toLower(a)],
        e.aliasText = reduce(t = '', a IN aliases | t + ' ' + a)`;

// Entities written before nameKey / aliasSources existed. Their aliases are
// credited to every document that mentions the entity, so an alias goes away
// once all of those documents are deleted or rebuilt.
const MIGRATE_ENTITIES = `
    MATCH (e:Entity) WHERE e.nameKey IS NULL
    OPTIONAL MATCH (c:Chunk)-[:MENTIONS]->(e)
    WITH e, collect(DISTINCT c.documentId) AS docs
    SET e.nameKey = toLower(e.name),
        e.aliasSources = reduce(acc = [], d IN docs | acc + [a IN coalesce(e.aliases, []) | d + $sep + a])
    ${DERIVE_ALIASES}`;

async function ensureGraphSchema() {
    for (const statement of SCHEMA) {
        try {
            await run(statement);
        } catch (err) {
            // Not fatal (graph features still work, some more slowly), but
            // worth knowing: e.g. without the full-text index entity linking
            // falls back to substring matching.
            logger.warn(`Neo4j schema statement failed (${statement.slice(0, 60)}...):`, err.message);
        }
    }
    try {
        await run(MIGRATE_ENTITIES, { sep: ALIAS_SEP });
    } catch (err) {
        logger.warn('Neo4j entity migration failed:', err.message);
    }
}

// ---------- Writing a document's graph ----------

export async function upsertDocument(tenantKey, documentId, pageCount) {
    if (!driver) return;
    await run(
        `MERGE (d:Document {indexName: $tenantKey, documentId: $documentId})
         SET d.pageCount = $pageCount, d.updatedAt = datetime()`,
        { tenantKey, documentId, pageCount }
    );
}

export async function batchUpsertChunks(tenantKey, documentId, chunks) {
    if (!driver || !chunks.length) return;
    await run(
        `MATCH (d:Document {indexName: $tenantKey, documentId: $documentId})
         UNWIND $rows AS row
         MERGE (c:Chunk {indexName: $tenantKey, id: row.id})
         SET c.text = row.text, c.page = row.page, c.pageEnd = row.pageEnd, c.index = row.idx, c.documentId = $documentId
         MERGE (c)-[:PART_OF]->(d)`,
        {
            tenantKey,
            documentId,
            rows: chunks.map((c) => ({ id: c.id, text: c.text, page: c.page ?? null, pageEnd: c.pageEnd ?? null, idx: c.index })),
        }
    );
}

/**
 * Remove one document's chunks, relations and node, the aliases and
 * description it gave to entities that other documents still use, then
 * orphaned entities.
 */
export async function clearGraphDocument(tenantKey, documentId) {
    if (!driver) return;
    const params = { tenantKey, documentId };
    await run(
        `MATCH (:Entity {indexName: $tenantKey})-[r:RELATES_TO {documentId: $documentId}]->()
         DELETE r`,
        params
    );
    // Before its chunks go: they lead to every entity the document touched.
    await run(
        `MATCH (:Chunk {indexName: $tenantKey, documentId: $documentId})-[:MENTIONS]->(e:Entity)
         WITH DISTINCT e
         SET e.aliasSources = [s IN coalesce(e.aliasSources, []) WHERE NOT s STARTS WITH $prefix],
             e.description = CASE WHEN e.descriptionDoc = $documentId THEN null ELSE e.description END,
             e.descriptionDoc = CASE WHEN e.descriptionDoc = $documentId THEN null ELSE e.descriptionDoc END
         ${DERIVE_ALIASES}`,
        { ...params, prefix: `${documentId}${ALIAS_SEP}`, sep: ALIAS_SEP }
    );
    await run(`MATCH (c:Chunk {indexName: $tenantKey, documentId: $documentId}) DETACH DELETE c`, params);
    await run(`MATCH (d:Document {indexName: $tenantKey, documentId: $documentId}) DETACH DELETE d`, params);
    // Entities no remaining passage of this user mentions.
    await run(
        `MATCH (e:Entity {indexName: $tenantKey})
         WHERE NOT EXISTS { MATCH (:Chunk)-[:MENTIONS]->(e) }
         DETACH DELETE e`,
        params
    );
}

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

// Each alias is recorded with the document that added it (aliasSources), so
// deleting or rebuilding that document removes exactly its aliases. No APOC
// needed.
const ENTITY_UPSERT = `
    UNWIND $rows AS row
    MERGE (e:Entity {indexName: $tenantKey, name: row.name, type: row.type})
    SET e.nameKey = toLower(row.name),
        e.descriptionDoc = CASE WHEN coalesce(row.description, '') <> '' THEN $documentId ELSE e.descriptionDoc END,
        e.description = CASE WHEN coalesce(row.description, '') <> '' THEN row.description ELSE e.description END,
        e.aliasSources = reduce(acc = [], s IN coalesce(e.aliasSources, []) +
                [a IN coalesce(row.aliases, []) WHERE $documentId IS NOT NULL | $documentId + $sep + a] |
            CASE WHEN s IN acc THEN acc ELSE acc + s END)
    ${DERIVE_ALIASES}`;

/** @param {string} documentId the document the entities' aliases and descriptions come from */
export async function batchUpsertEntities(tenantKey, entities, documentId = null) {
    if (!driver) return;
    const rows = mergeEntityRows(entities);
    if (rows.length) await run(ENTITY_UPSERT, { tenantKey, rows, documentId, sep: ALIAS_SEP });
}

export async function batchLinkChunkEntities(tenantKey, links) {
    if (!driver) return;
    const seen = new Set();
    const rows = [];
    for (const l of links) {
        if (!l?.chunkId || !l?.name || !l?.type) continue;
        const key = `${l.chunkId}||${l.name}||${l.type}`;
        if (seen.has(key)) continue;
        seen.add(key);
        rows.push({ chunkId: l.chunkId, name: l.name, type: l.type });
    }
    if (!rows.length) return;
    await run(
        `UNWIND $rows AS row
         MATCH (c:Chunk {indexName: $tenantKey, id: row.chunkId})
         MATCH (e:Entity {indexName: $tenantKey, name: row.name, type: row.type})
         MERGE (c)-[:MENTIONS]->(e)`,
        { tenantKey, rows }
    );
}

/**
 * Write relations with their provenance: evidence quotes, source chunk ids and
 * pages, so a relationship answer can cite every hop.
 */
export async function batchUpsertRelations(tenantKey, relations, documentId) {
    if (!driver) return;
    const seen = new Set();
    const rows = [];
    for (const r of relations) {
        if (!r?.from || !r?.to || !r?.type) continue;
        const key = `${r.from}||${r.fromType}||${r.to}||${r.toType}||${r.type}`;
        if (seen.has(key)) continue;
        seen.add(key);
        rows.push({
            from: r.from, fromType: r.fromType, to: r.to, toType: r.toType, type: r.type,
            evidence: r.evidence || (r.evidences || [])[0] || '',
            evidences: r.evidences || (r.evidence ? [r.evidence] : []),
            chunkIds: r.chunkIds || [],
            pages: r.pages || [],
            dates: r.dates || [],
            details: r.details || [],
            weight: r.weight || 1,
        });
    }
    if (!rows.length) return;
    const endpoints = mergeEntityRows(rows.flatMap((r) => [
        { name: r.from, type: r.fromType },
        { name: r.to, type: r.toType },
    ]));
    await run(ENTITY_UPSERT, { tenantKey, rows: endpoints, documentId, sep: ALIAS_SEP });
    await run(
        `UNWIND $rows AS row
         MATCH (a:Entity {indexName: $tenantKey, name: row.from, type: row.fromType})
         MATCH (b:Entity {indexName: $tenantKey, name: row.to, type: row.toType})
         MERGE (a)-[r:RELATES_TO {type: row.type, documentId: $documentId}]->(b)
         SET r.evidence = row.evidence,
             r.evidences = row.evidences,
             r.chunkIds = row.chunkIds,
             r.pages = row.pages,
             r.dates = row.dates,
             r.details = row.details,
             r.weight = row.weight`,
        { tenantKey, rows, documentId }
    );
}

/** Existing entity names/types/aliases of a user, to merge new mentions into. */
export async function listEntityKeys(tenantKey) {
    if (!driver) return [];
    const records = await run(
        'MATCH (e:Entity {indexName: $tenantKey}) RETURN e.name AS name, e.type AS type, coalesce(e.aliases, []) AS aliases',
        { tenantKey },
        { read: true }
    );
    return records.map((rec) => ({ name: rec.get('name'), type: rec.get('type'), aliases: rec.get('aliases') }));
}

/**
 * Whether the database has room for another graph. Neo4j Aura has hard
 * node/relationship limits per instance; all users share one instance.
 */
export async function checkCapacity({
    maxNodes = GRAPH_MAX_NODES,
    maxRelationships = GRAPH_MAX_RELATIONSHIPS,
} = {}) {
    if (!driver) return { ok: false, message: 'Neo4j is not connected' };
    const [[n], [r]] = await Promise.all([
        run('MATCH (n) RETURN count(n) AS c', {}, { read: true }),
        run('MATCH ()-[r]->() RETURN count(r) AS c', {}, { read: true }),
    ]);
    const nodes = toPlain(n.get('c'));
    const relationships = toPlain(r.get('c'));
    const ok = nodes < maxNodes && relationships < maxRelationships;
    return {
        ok,
        nodes,
        relationships,
        message: ok ? '' :
            `Knowledge graph storage is full (${nodes} nodes, ${relationships} relationships; ` +
            `limits ${maxNodes}/${maxRelationships}). The PDF is still searchable without a graph.`,
    };
}

// ---------- Reading (agent tools) ----------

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
 * server) with a timeout. `$indexName` is always bound to the tenant key.
 * Only call this with Cypher written in this codebase (see queries.js) —
 * never with model-generated Cypher, which cannot be tenant-scoped safely.
 */
export async function queryGraph(tenantKey, cypher, params = {}) {
    if (!driver) return { records: [], count: 0 };
    const records = (await run(cypher, { ...params, indexName: tenantKey }, { read: true, timeout: GRAPH_QUERY_TIMEOUT_MS }))
        .map((r) => Object.fromEntries(r.keys.map((k) => [k, toPlain(r.get(k))])));
    return { records, count: records.length };
}

export async function listDocuments(tenantKey, documentIds = null) {
    const { records } = await queryGraph(tenantKey,
        `MATCH (d:Document {indexName: $indexName})
         WHERE $docIds IS NULL OR d.documentId IN $docIds
         RETURN d.documentId AS documentId, d.pageCount AS pageCount`,
        { docIds: documentIds });
    return records;
}

export async function findSharedEntities(tenantKey, documentIds = null) {
    const { records } = await queryGraph(tenantKey,
        `MATCH (c:Chunk {indexName: $indexName})-[:MENTIONS]->(e:Entity {indexName: $indexName})
         WHERE $docIds IS NULL OR c.documentId IN $docIds
         WITH e, collect(DISTINCT c.documentId) AS docs
         WHERE size(docs) > 1
         RETURN e.name AS name, e.type AS type, docs
         ORDER BY size(docs) DESC
         LIMIT 40`,
        { docIds: documentIds });
    return records.map((r) => ({ ...r, docCount: r.docs.length }));
}

const LUCENE_SPECIAL = /[+\-&|!(){}\[\]^"~*?:\\/]/g;

/** Lucene phrase query for a mention ('' when nothing searchable is left). */
export function entityPhraseQuery(mention) {
    const terms = String(mention || '').replace(LUCENE_SPECIAL, ' ').split(/\s+/).filter(Boolean).slice(0, 8);
    return terms.length ? `"${terms.join(' ')}"` : '';
}

/** Lucene query for fuzzy entity lookup: exact phrase boosted, then fuzzy terms. */
export function entitySearchQuery(mention) {
    const terms = String(mention || '').replace(LUCENE_SPECIAL, ' ').split(/\s+/).filter(Boolean).slice(0, 8);
    if (terms.length === 0) return '';
    const phrase = `"${terms.join(' ')}"^4`;
    const fuzzy = terms.map((t) => (t.length >= 5 ? `${t}~1` : t)).join(' AND ');
    return `${phrase} OR (${fuzzy})`;
}

/**
 * Link a mention from a question (an abbreviation, a short or misspelled
 * name) to entity nodes. Exact name/alias matches come first, then fuzzy
 * full-text matches. Only entities mentioned by the allowed documents are
 * returned.
 *
 * @returns {Promise<Array<{ name: string, type: string, score: number }>>}
 */
export async function linkEntities(tenantKey, mention, { documentIds = null, limit = 3 } = {}) {
    if (!driver) return [];
    const m = String(mention || '').trim();
    if (!m) return [];
    const params = { m, docIds: documentIds, limit: neo4j.int(limit) };
    const inScope = `($docIds IS NULL OR EXISTS { MATCH (c:Chunk {indexName: $indexName})-[:MENTIONS]->(e) WHERE c.documentId IN $docIds })`;

    // Exact and fuzzy lookups run at once: the exact one rarely fills the
    // limit on its own, so running them in sequence cost a round trip.
    // Exact match: the name through the (indexName, nameKey) index, an alias
    // through the full-text index, confirmed exactly against aliasKeys.
    const key = m.toLowerCase();
    const phrase = entityPhraseQuery(m);
    const aliasBranch = phrase
        ? `UNION
             CALL db.index.fulltext.queryNodes('${ENTITY_SEARCH_INDEX}', $phrase) YIELD node AS e
             WITH e WHERE e.indexName = $indexName AND $key IN coalesce(e.aliasKeys, [])
             RETURN e`
        : '';
    const exactQuery = queryGraph(tenantKey,
        `CALL {
             MATCH (e:Entity {indexName: $indexName, nameKey: $key}) RETURN e
             ${aliasBranch}
         }
         WITH e WHERE ${inScope}
         RETURN e.name AS name, e.type AS type, 100.0 AS score
         LIMIT $limit`,
        { ...params, key, phrase })
        // Full-text index missing: scan the user's entities.
        .catch(() => queryGraph(tenantKey,
            `MATCH (e:Entity {indexName: $indexName})
             WHERE (toLower(e.name) = toLower($m) OR any(a IN coalesce(e.aliases, []) WHERE toLower(a) = toLower($m)))
               AND ${inScope}
             RETURN e.name AS name, e.type AS type, 100.0 AS score
             LIMIT $limit`,
            params));
    const fuzzyText = entitySearchQuery(m);
    const fuzzyQuery = !fuzzyText ? Promise.resolve({ records: [] }) : queryGraph(tenantKey,
        `CALL db.index.fulltext.queryNodes('${ENTITY_SEARCH_INDEX}', $q) YIELD node AS e, score
         WHERE e.indexName = $indexName AND ${inScope}
         RETURN e.name AS name, e.type AS type, score
         LIMIT $limit`,
        { ...params, q: fuzzyText })
        // Full-text index missing: substring match.
        .catch(() => queryGraph(tenantKey,
            `MATCH (e:Entity {indexName: $indexName})
             WHERE (toLower(e.name) CONTAINS toLower($m) OR any(a IN coalesce(e.aliases, []) WHERE toLower(a) CONTAINS toLower($m)))
               AND ${inScope}
             RETURN e.name AS name, e.type AS type, 1.0 AS score
             LIMIT $limit`,
            params));
    const [exact, fuzzy] = await Promise.all([exactQuery, fuzzyQuery]);

    const results = [...exact.records];
    for (const r of fuzzy.records) {
        if (!results.some((x) => x.name === r.name && x.type === r.type)) results.push(r);
    }
    return results.slice(0, limit);
}

/** Chunk passages by id (for relation evidence), in the order asked for. */
export async function getChunksByIds(tenantKey, ids) {
    if (!driver || !ids?.length) return [];
    const res = await queryGraph(tenantKey,
        `MATCH (c:Chunk {indexName: $indexName}) WHERE c.id IN $ids
         RETURN c.id AS id, c.documentId AS documentId, c.page AS page, c.pageEnd AS pageEnd, c.text AS text, c.index AS idx`,
        { ids });
    const order = new Map(ids.map((id, i) => [id, i]));
    return res.records.sort((a, b) => order.get(a.id) - order.get(b.id));
}
