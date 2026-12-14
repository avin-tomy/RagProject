import { tool } from '@langchain/core/tools';
import { z } from 'zod';
import neo4j from 'neo4j-driver';
import * as graph from '../graph/graph.js';
import { pageRange } from '../utils/pageRange.js';
import { formatScoreRange } from '../utils/scoreRange.js';
import { normalizeName } from '../utils/normalize.js';
import { withRetry } from '../utils/retry.js';
import { reciprocalRankFusion } from './chunkStore.js';
import { GRAPH_OPERATIONS, RELATED_RELATIONS, ENTITY_PASSAGES, FAMILY_EDGES } from '../graph/queries.js';
import { buildFamily, describeKinship, LEGAL_KINDS } from '../graph/kinship.js';
import { logger } from '../utils/logger.js';
import { relationLabel } from '../graph/graphNormalize.js';

// ---------------------------------------------------------------------------
// Document scoping
// ---------------------------------------------------------------------------

function stripPdf(n) {
    return n.endsWith('pdf') ? n.slice(0, -3) : n;
}

/**
 * Resolve a document name given by the model to one of the allowed documents.
 * Returns { doc } or { error }. Never silently falls back to "all documents",
 * and never picks one of several equally plausible matches.
 */
export function resolveDocument(name, documents = []) {
    const docs = documents || [];
    const wanted = stripPdf(normalizeName(name));
    if (!wanted) return { error: 'Empty document name.' };

    const exact = docs.filter((d) => stripPdf(normalizeName(d.name)) === wanted
        || String(d.documentId) === String(name).trim());
    if (exact.length === 1) return { doc: exact[0] };

    const partial = docs.filter((d) => {
        const n = stripPdf(normalizeName(d.name));
        return n && (n.includes(wanted) || wanted.includes(n));
    });
    if (partial.length === 1) return { doc: partial[0] };

    const available = docs.map((d) => d.name).join(', ') || 'none';
    if (partial.length > 1) {
        return { error: `"${name}" matches several documents (${partial.map((d) => d.name).join(', ')}). Use the exact name.` };
    }
    return { error: `No document named "${name}" is available. Available documents: ${available}` };
}

/**
 * Work out which documents a tool call may read.
 * - `document` given: exactly that document (must be in the allowed set).
 * - otherwise: every allowed document (the session's selection).
 */
function scopeFor(document, { documents = [], documentFilter = null } = {}) {
    if (document) {
        const { doc, error } = resolveDocument(document, documents);
        if (error) return { error };
        return {
            documentIds: [String(doc.documentId)],
            filter: { documentId: String(doc.documentId) },
            label: doc.name,
        };
    }
    const ids = (documents || []).map((d) => String(d.documentId)).filter(Boolean);
    return {
        documentIds: ids.length ? ids : null,
        filter: documentFilter || null,
        label: null,
    };
}

function sourceName(meta = {}, documents = []) {
    const byId = (documents || []).find((d) => String(d.documentId) === String(meta.documentId));
    return byId?.name ?? meta.source ?? 'doc';
}

function chunkIndexFromId(id) {
    const m = /-(\d+)$/.exec(String(id ?? ''));
    return m ? Number(m[1]) : Number.MAX_SAFE_INTEGER;
}

function vectorDocToHit(doc, score, documents) {
    const documentId = doc.metadata?.documentId ?? '';
    return {
        id: doc.id ?? `${documentId}::${String(doc.pageContent).slice(0, 80)}`,
        documentId,
        source: sourceName(doc.metadata, documents),
        text: doc.pageContent,
        page: doc.metadata?.page,
        pageEnd: doc.metadata?.pageEnd,
        score,
    };
}

function hitLabel(hit) {
    const range = pageRange({ metadata: { page: hit.page, pageEnd: hit.pageEnd } }) ?? 'unknown';
    return `[Page ${range} | ${hit.source}]`;
}

/**
 * Passages as labelled text. With `shown` (the ids already returned while
 * answering this question), a repeated passage becomes a one-line reference:
 * its text is already in the conversation.
 */
function formatHits(hits, shown = null) {
    return hits.map((h) => {
        if (shown && h.id != null) {
            if (shown.has(h.id)) return `${hitLabel(h)}\n(same passage as in an earlier tool result above)`;
            shown.add(h.id);
        }
        return `${hitLabel(h)}\n${h.text}`;
    }).join('\n\n---\n\n');
}

async function searchVectors(vectorStore, query, k, filter) {
    const result = await withRetry(
        () => vectorStore.similaritySearchWithScore(query, k, filter || undefined),
        { label: 'Vector search', maxAttempts: 3, baseDelayMs: 500 }
    );
    if (!result.ok) throw new Error(`Vector search failed: ${result.message}`);
    return result.value ?? [];
}

/**
 * Chunks covering one page, in reading order. Prefers the persisted chunk
 * store (exact, ordered). Falls back to a metadata-filtered vector query and
 * sorts the result by chunk index.
 */
async function loadPageHits({ page, scope, vectorStore, chunkStore, documents, limit = 50 }) {
    if (chunkStore && await chunkStore.hasChunks(scope.documentIds)) {
        const stored = await chunkStore.getPageChunks({ page, documentIds: scope.documentIds });
        // Older PDFs may have no stored chunks; fall through to the vectors.
        if (stored.length) return stored.slice(0, limit);
    }

    const pageFilter = {
        $or: [
            { page },
            { pageEnd: page },
            { $and: [{ page: { $lt: page } }, { pageEnd: { $gt: page } }] },
        ],
    };
    const filter = scope.filter ? { $and: [scope.filter, pageFilter] } : pageFilter;
    const results = await searchVectors(vectorStore, `page ${page}`, limit, filter);
    return results
        .map(([doc, score]) => vectorDocToHit(doc, score, documents))
        .sort((a, b) => String(a.documentId).localeCompare(String(b.documentId))
            || chunkIndexFromId(a.id) - chunkIndexFromId(b.id));
}

// ---------------------------------------------------------------------------
// Retrieval tools
// ---------------------------------------------------------------------------

export function createSearchTool(vectorStore, {
    scoreThreshold,
    defaultTopK = 6,
    documentFilter = null,
    documents = [],
    chunkStore = null,
    shown = null,
} = {}) {
    const docNames = (documents || []).map((d) => d.name).join(', ') || 'none';
    return tool(
        async ({ query, topK, document }) => {
            const q = (query || '').trim();
            if (!q) {
                return JSON.stringify({ query: '', context: '', pages: [], scoreRange: null, count: 0 });
            }
            const k = Math.min(Math.max(topK ?? defaultTopK, 1), 20);

            const scope = scopeFor(document, { documents, documentFilter });
            if (scope.error) {
                return JSON.stringify({ query: q, error: scope.error, context: '', pages: [], count: 0 });
            }
            if (scope.label) logger.debug(`Searching in document: "${scope.label}"`);
            logger.debug(`Searching the index for: "${q}" (top ${k})...` + (scope.filter ? ` [filter: ${JSON.stringify(scope.filter)}]` : ''));

            // Hybrid retrieval: exact-term keyword matches complement dense
            // similarity (identifiers, ratios, amounts, clause numbers). Both
            // run at once; the keyword side is local and never fails the search.
            const [results, keywordHits] = await Promise.all([
                searchVectors(vectorStore, q, k, scope.filter),
                chunkStore
                    ? Promise.resolve()
                        .then(() => chunkStore.keywordSearch({ query: q, k, documentIds: scope.documentIds }))
                        .catch((err) => { logger.warn('Keyword search failed:', err.message); return []; })
                    : [],
            ]);
            const denseHits = results
                .filter(([, score]) => score >= scoreThreshold)
                .map(([doc, score]) => vectorDocToHit(doc, score, documents));
            const hits = keywordHits.length
                ? reciprocalRankFusion([denseHits, keywordHits], { limit: k })
                : denseHits;

            const pages = [...new Set(hits.map((h) => pageRange({ metadata: h })).filter(Boolean))];
            const scoreRange = formatScoreRange(results.map(([, score]) => score));

            logger.debug(
                `  Retrieved ${results.length} chunks; kept ${denseHits.length} above the ` +
                `${scoreThreshold} threshold` +
                (keywordHits.length ? `, ${keywordHits.length} keyword matches` : '') +
                (scoreRange ? ` (scores ${scoreRange})` : '') +
                (pages.length ? ` (page(s): ${pages.join(', ')})` : '')
            );

            if (hits.length === 0) {
                return JSON.stringify({ query: q, context: '', pages: [], scoreRange, count: 0 });
            }

            return JSON.stringify({ query: q, context: formatHits(hits, shown), pages, scoreRange, count: hits.length });
        },
        {
            name: 'search_documents',
            description:
                'Search the indexed PDF documents for passages relevant to a query (semantic + keyword). ' +
                'Use this for any factual question about the documents. For complex or relational questions, ' +
                'decompose into focused sub-queries and call this tool several times (in parallel when independent). ' +
                'Prefer specific standalone search phrases and include exact terms (names, codes, figures) when known. ' +
                'Do not repeat the same query; vary phrasing for different aspects. ' +
                'If results are partial, try broader or differently worded queries, or fetch the full page with get_page_content. ' +
                `Available documents: ${docNames}. Pass "document" to search only one of them.`,
            schema: z.object({
                query: z.string().describe('A focused, standalone search query'),
                topK: z.number().int().min(1).max(20).optional()
                    .describe(`Number of chunks to retrieve for THIS search: 4-6 for a single fact, 8-12 for broader coverage. Defaults to ${defaultTopK}.`),
                document: z.string().optional()
                    .describe(`Restrict search to one document by its exact name. Available: ${docNames}`),
            }),
        }
    );
}

export function createDocumentListTool(documents = []) {
    return tool(
        async () => {
            if (!documents || documents.length === 0) {
                return JSON.stringify({ documents: [], message: 'No documents indexed.' });
            }
            return JSON.stringify({
                documents: documents.map((d) => ({ name: d.name, id: d.documentId, pages: d.pageCount || undefined })),
                count: documents.length,
            });
        },
        {
            name: 'list_documents',
            description:
                'List all documents (PDFs) available for search. Use this to discover ' +
                'document names, then pass the exact name to search_documents or get_page_content ' +
                'via the "document" parameter to search a specific document.',
            schema: z.object({}),
        }
    );
}

export function createPageContentTool(vectorStore, { documentFilter = null, documents = [], chunkStore = null, shown = null } = {}) {
    const docNames = (documents || []).map((d) => d.name).join(', ');
    return tool(
        async ({ page, topK, document }) => {
            const scope = scopeFor(document, { documents, documentFilter });
            if (scope.error) {
                return JSON.stringify({ page, error: scope.error, content: '', chunks: 0 });
            }
            logger.debug(`Fetching content for page ${page}${scope.label ? ` of "${scope.label}"` : ''}...`);

            const hits = await loadPageHits({
                page, scope, vectorStore, chunkStore, documents, limit: topK ?? 50,
            });
            if (hits.length === 0) {
                return JSON.stringify({ page, content: '', chunks: 0, message: 'No content found for this page.' });
            }
            const sources = [...new Set(hits.map((h) => h.source))];
            const pages = [...new Set(hits.map((h) => pageRange({ metadata: h })).filter(Boolean))];
            return JSON.stringify({ page, content: formatHits(hits, shown), pages, sources, chunks: hits.length });
        },
        {
            name: 'get_page_content',
            description:
                'Retrieve the full text of a specific page, in reading order. ' +
                'Use this when the user asks about a specific page, when search snippets are fragmented, ' +
                'or when a passage references another page/section/table. ' +
                'When several documents are available, pass "document" to avoid mixing pages from different files. ' +
                (docNames ? `Available documents: ${docNames}.` : ''),
            schema: z.object({
                page: z.number().int().min(1).describe('The page number to retrieve'),
                topK: z.number().int().min(1).max(50).optional().describe('Max chunks to fetch (default 50)'),
                document: z.string().optional().describe('Restrict to a specific document by name'),
            }),
        }
    );
}

const NUMBER_TOKEN = /(?:^|\s)[-(]?(?:Rs\.?|₹|\$|€)?\s?\d[\d,]*(?:\.\d+)?%?\)?(?=\s|$)/g;

export function findTableLines(text) {
    return String(text || '').split('\n').filter((line) => {
        const t = line.trim();
        if (t.length < 6) return false;
        if (/\t|\s{2,}|\s\|\s/.test(t)) return true;
        return (t.match(NUMBER_TOKEN) || []).length >= 3;
    });
}

export function createExtractTablesTool(vectorStore, { documentFilter = null, documents = [], chunkStore = null, shown = null } = {}) {
    return tool(
        async ({ page, document }) => {
            const scope = scopeFor(document, { documents, documentFilter });
            if (scope.error) {
                return JSON.stringify({ page, error: scope.error, content: '', hasTables: false });
            }
            logger.debug(`Extracting tables from page ${page}...`);
            const hits = await loadPageHits({ page, scope, vectorStore, chunkStore, documents });
            if (hits.length === 0) {
                return JSON.stringify({ page, content: '', tableLineCount: 0, hasTables: false, message: 'No content found for this page.' });
            }
            // The table rows are part of `content`; returning them separately
            // as well doubled the tokens of every table page.
            const tableLineCount = findTableLines(hits.map((h) => h.text).join('\n')).length;
            const content = formatHits(hits, shown);
            return JSON.stringify({
                page,
                content,
                tableLineCount,
                hasTables: tableLineCount > 0,
                message: tableLineCount > 0
                    ? `Found ${tableLineCount} table-like lines on page ${page}. Columns are separated by " | ". ` +
                      'Read the content to map each value to its row and column header.'
                    : 'No table-like structures detected on this page; the full page content is included.',
            });
        },
        {
            name: 'extract_tables',
            description:
                'Get the tabular data (schedules, rates, figures, timelines, lists of people or items) ' +
                'on a specific page, with columns separated by " | ". ' +
                'Use this when the user asks about tables, slabs, or structured data.',
            schema: z.object({
                page: z.number().int().min(1).describe('The page number to extract tables from'),
                document: z.string().optional().describe('Restrict to a specific document by name'),
            }),
        }
    );
}

// ---------------------------------------------------------------------------
// Knowledge-graph tools (queries live in ../graph/queries.js)
//
// Entity names in questions are linked to graph nodes by exact name/alias and
// fuzzy full-text search (graph.linkEntities), so an abbreviation, a short
// name and the full name reach the same node.
// ---------------------------------------------------------------------------

function graphDocIds(documents) {
    const ids = (documents || []).map((d) => String(d.documentId)).filter(Boolean);
    return ids.length ? ids : null;
}

// The model may ask for CHILD_OF or MARRIED_TO; the graph stores the
// canonical label (PARENT_OF, SPOUSE_OF). Traversal ignores direction.
function normalizeRelationType(relationType) {
    return relationType?.trim() ? relationLabel(relationType).type : null;
}

/** Convert a mixed RELATES_TO / MENTIONS path into hops. */
export function pathToHops(nodes = [], rels = []) {
    const hops = [];
    for (let i = 0; i < rels.length; i++) {
        const r = rels[i];
        if (r.kind === 'RELATES_TO') {
            hops.push({
                from: r.start, relation: r.relation, to: r.end, evidence: r.evidence,
                pages: r.pages || [], chunkIds: r.chunkIds || [], documentId: r.documentId,
                dates: r.dates || [], details: r.details || [],
            });
        } else if (r.kind === 'MENTIONS') {
            const left = nodes[i];
            const chunk = nodes[i + 1];
            const right = nodes[i + 2];
            if (left?.entity && chunk?.chunk && right?.entity) {
                hops.push({
                    from: left.entity, relation: 'MENTIONED_TOGETHER', to: right.entity,
                    pages: [chunk.page, chunk.pageEnd].filter((p) => typeof p === 'number'),
                    chunkIds: [chunk.chunk], documentId: chunk.documentId, inferred: true,
                });
                i++; // the second MENTIONS edge of the pair
            }
        }
    }
    return hops;
}

/** One readable line per hop, with its citation. */
export function formatHop(h, documents = []) {
    const pages = [...new Set((h.pages || []).filter((p) => typeof p === 'number'))];
    const src = h.documentId ? sourceName({ documentId: h.documentId }, documents) : null;
    const cite = pages.length
        ? ` [Page ${pages.join(', ')}${src ? ` | ${src}` : ''}]`
        : (src ? ` [${src}]` : '');
    const qualifiers = [...(h.details || []), ...(h.dates || [])].filter(Boolean).slice(0, 4);
    const rel = h.inferred
        ? 'is mentioned together with'
        : `—${h.relation}${qualifiers.length ? ` (${qualifiers.join('; ')})` : ''}→`;
    const evidence = h.evidence ? ` — "${String(h.evidence).slice(0, 240)}"` : '';
    return `${h.from} ${rel} ${h.to}${cite}${evidence}`;
}

async function chunkPassages(graphClient, indexName, chunkIds, documents, limit) {
    const ids = [...new Set(chunkIds.filter(Boolean))].slice(0, limit);
    if (!ids.length) return [];
    const rows = await graphClient.getChunksByIds(indexName, ids);
    return rows.map((c) => ({
        id: c.id,
        source: sourceName({ documentId: c.documentId }, documents),
        page: c.page,
        pageEnd: c.pageEnd ?? undefined,
        text: c.text,
    }));
}

export function createGraphTool(indexName, { documents = [], graphClient = graph } = {}) {
    return tool(
        async ({ operation, entity, target, type, relationType, hops, limit }) => {
            if (!graphClient.getDriver()) {
                return JSON.stringify({ error: 'Graph database not configured' });
            }
            const docIds = graphDocIds(documents);
            const lim = Math.min(Math.max(Number(limit) || 25, 1), 100);
            const params = {
                docIds,
                entity: entity?.trim() || null,
                target: target?.trim() || null,
                type: type?.trim() || null,
                relationType: normalizeRelationType(relationType),
                limit: neo4j.int(lim),
            };

            let cypher;
            if (operation === 'neighbors' || operation === 'path') {
                if (!params.entity) return JSON.stringify({ error: `"entity" is required for ${operation}` });
                if (operation === 'path' && !params.target) return JSON.stringify({ error: '"entity" and "target" are required for path' });
                const link = (m) => graphClient.linkEntities(indexName, m, { documentIds: docIds }).then((r) => r.map((e) => e.name));
                const [names, targets] = await Promise.all([
                    link(params.entity),
                    operation === 'path' ? link(params.target) : null,
                ]);
                params.names = names;
                if (operation === 'path') params.targets = targets;
                if (!params.names.length) {
                    return JSON.stringify({ operation, records: [], count: 0, message: `No entity matching "${params.entity}" in the knowledge graph. Try another name, or use search_documents.` });
                }
                if (operation === 'path') {
                    if (!params.targets.length) {
                        return JSON.stringify({ operation, records: [], count: 0, message: `No entity matching "${params.target}" in the knowledge graph.` });
                    }
                    cypher = GRAPH_OPERATIONS.path(Math.min(Math.max(Number(hops) || 4, 1), 5));
                } else {
                    cypher = GRAPH_OPERATIONS.neighbors(Math.min(Math.max(Number(hops) || 1, 1), 3));
                }
            } else {
                cypher = GRAPH_OPERATIONS[operation];
            }
            if (typeof cypher !== 'string') return JSON.stringify({ error: `Unknown operation "${operation}"` });

            logger.debug(`Querying graph: ${operation}`, params.entity ?? '', params.target ?? '');
            const res = await graphClient.queryGraph(indexName, cypher, params);
            const out = { operation, ...res };
            if (operation === 'neighbors' || operation === 'path') {
                out.matched = { entity: params.names, target: params.targets };
                out.summary = (res.records || []).map((r) => r.triples.map((h) => formatHop(h, documents)).join('\n  then '));
            }
            return JSON.stringify(out);
        },
        {
            name: 'query_graph',
            description:
                'Query the knowledge graph (entities and relations extracted from the documents). ' +
                'Relation labels are normalised: family links are PARENT_OF (parent → child), ADOPTED (adoptive parent → child), ' +
                'BIOLOGICAL_PARENT_OF, STEP_PARENT_OF, SPOUSE_OF, SIBLING_OF, HALF_SIBLING_OF; use relation_types to see the others. ' +
                'Operations: ' +
                '"neighbors" (entity, optional relationType, hops 1-3): relations around an entity, including multi-hop chains (e.g. relationType PARENT_OF with hops 2 for parents, children and grandparents); ' +
                '"path" (entity, target, hops up to 5): explicit relation chains between two entities; ' +
                '"list_entities" (optional type, optional entity name filter): entities with the pages that mention them; ' +
                '"entity_types" / "relation_types": what kinds of entities and relations exist. ' +
                'For questions about how several entities are connected, prefer explore_relationship. ' +
                'Entity names match by name, alias or abbreviation (fuzzy).',
            schema: z.object({
                operation: z.enum(['neighbors', 'path', 'list_entities', 'entity_types', 'relation_types']),
                entity: z.string().optional().describe('Entity name, alias or abbreviation'),
                target: z.string().optional().describe('Second entity, for "path"'),
                type: z.string().optional().describe('Entity type filter, for "list_entities"'),
                relationType: z.string().optional().describe('Relation label filter, e.g. PARENT_OF, EMPLOYED_BY, OWNS'),
                hops: z.number().int().min(1).max(5).optional().describe('Traversal depth (neighbors default 1, path default 4)'),
                limit: z.number().int().min(1).max(100).optional().describe('Max rows (default 25)'),
            }),
        }
    );
}

/**
 * Kinship of A to B computed from the parent edges, as sentences for the
 * agent: by descent (legal and, when it differs, counting biological-only
 * parents), otherwise through a spouse ("in-law"), shortest routes first.
 * @returns {string|null}
 */
export function kinshipSentence(family, spouses, a, b) {
    if (!family) return null;
    const line = (l) => l.join(' → ');
    const describe = (k, x, y) => `${x} is ${y}'s ${k.relation} (nearest common ancestor${k.commonAncestors.length > 1 ? 's' : ''}: ` +
        `${k.commonAncestors.join(' and ')}; lines of descent: ${line(k.lineA)} and ${line(k.lineB)}).`;

    const legal = describeKinship(family, a, b, { kinds: LEGAL_KINDS });
    const full = describeKinship(family, a, b);
    if (legal && full && full.relation !== legal.relation) {
        return `Legally: ${describe(legal, a, b)} Counting biological parentage: ${describe(full, a, b)}`;
    }
    if (full) return describe(full, a, b);

    const inLaw = [];
    for (const s of spouses.get(a) || []) {
        const k = describeKinship(family, s, b);
        if (k) inLaw.push({ n: k.generations, text: `${a} is the spouse of ${s}, who is ${b}'s ${k.relation} (${line(k.lineA)} and ${line(k.lineB)}).` });
    }
    for (const s of spouses.get(b) || []) {
        const k = describeKinship(family, a, s);
        if (k) inLaw.push({ n: k.generations, text: `${a} is ${s}'s ${k.relation}, and ${s} is ${b}'s spouse (${line(k.lineA)} and ${line(k.lineB)}).` });
    }
    return inLaw.length ? inLaw.sort((x, y) => x.n - y.n).slice(0, 2).map((x) => x.text).join(' Also: ') : null;
}

/**
 * One call for relationship questions: link every entity in the question to
 * the graph; for each pair compute their kinship (from parent edges) and find
 * connecting chains (through people and organisations first, then any
 * relation, then shared passages); list each entity's direct relations; and
 * return the source passages for citation.
 */
export function createExploreRelationshipTool(indexName, { documents = [], graphClient = graph, shown = null } = {}) {
    return tool(
        async ({ entities, relationType, hops }) => {
            if (!graphClient.getDriver()) {
                return JSON.stringify({ error: 'Graph database not configured' });
            }
            const mentions = [...new Set((entities || []).map((e) => String(e || '').trim()).filter(Boolean))].slice(0, 5);
            if (mentions.length === 0) return JSON.stringify({ error: 'Pass at least one entity name' });

            const docIds = graphDocIds(documents);
            const maxHops = Math.min(Math.max(Number(hops) || 4, 1), 5);
            const relType = normalizeRelationType(relationType);
            const base = { docIds, relationType: relType };
            logger.debug('Exploring relationships between:', mentions.join(' | '));

            // Independent graph queries run concurrently: one after another,
            // five entities took ~45 sequential database round trips.

            // 1. Entity linking.
            const matches = await Promise.all(mentions.map((m) => graphClient.linkEntities(indexName, m, { documentIds: docIds, limit: 2 })));
            const linked = [];
            const unmatched = [];
            mentions.forEach((m, i) => {
                if (matches[i].length) linked.push({ mention: m, names: matches[i].map((x) => x.name) });
                else unmatched.push(m);
            });

            const pairs = [];
            for (let i = 0; i < linked.length; i++) {
                for (let j = i + 1; j < linked.length; j++) pairs.push([linked[i], linked[j]]);
            }

            // Chains between two entities: through people and organisations
            // first, then any relation, then (if none) shared passages.
            async function pairPaths(a, b) {
                const params = { ...base, names: a.names, targets: b.names, limit: neo4j.int(3) };
                const explicit = await Promise.all([GRAPH_OPERATIONS.peoplePath, GRAPH_OPERATIONS.path]
                    .map((op) => graphClient.queryGraph(indexName, op(maxHops), params)));
                const seen = new Set();
                const paths = [];
                for (const r of explicit.flatMap((res) => res.records)) {
                    const sig = JSON.stringify(r.triples.map((h) => [h.from, h.relation, h.to]));
                    if (!seen.has(sig) && paths.length < 3) { seen.add(sig); paths.push({ hops: r.triples, inferred: false }); }
                }
                if (paths.length) return paths;
                return (await graphClient.queryGraph(indexName, GRAPH_OPERATIONS.coMentionPath(maxHops * 2), { ...params, limit: neo4j.int(2) })).records
                    .map((r) => ({ hops: pathToHops(r.nodes, r.rels), inferred: true }))
                    .filter((p) => p.hops.length);
            }

            // 2 and 3: pair connections, family edges (for kinship) and each
            // entity's direct relations (two levels when only one entity was
            // asked about), all at once.
            const depth = linked.length === 1 ? 2 : 1;
            const [pathsByPair, familyEdges, neighborResults] = await Promise.all([
                Promise.all(pairs.map(([a, b]) => pairPaths(a, b))),
                linked.length > 1
                    ? graphClient.queryGraph(indexName, FAMILY_EDGES, { docIds }).then((r) => r.records)
                    : null,
                Promise.all(linked.map((l) => graphClient.queryGraph(indexName, GRAPH_OPERATIONS.neighbors(depth),
                    { ...base, names: l.names, limit: neo4j.int(linked.length === 1 ? 30 : 12) }))),
            ]);

            let family = null;
            const spouses = new Map();
            if (familyEdges) {
                family = buildFamily(familyEdges);
                for (const e of familyEdges.filter((x) => x.type === 'SPOUSE_OF')) {
                    for (const [p, q] of [[e.from, e.to], [e.to, e.from]]) {
                        if (!spouses.has(p)) spouses.set(p, []);
                        spouses.get(p).push(q);
                    }
                }
            }

            const connections = [];
            const evidenceChunks = [];
            pairs.forEach(([a, b], idx) => {
                const paths = pathsByPair[idx];
                let kinship = null;
                for (const x of a.names) {
                    for (const y of b.names) kinship = kinship || kinshipSentence(family, spouses, x, y);
                }
                for (const p of paths) for (const h of p.hops) evidenceChunks.push(...(h.chunkIds || []));
                connections.push({
                    between: [a.mention, b.mention],
                    found: paths.length > 0 || Boolean(kinship),
                    ...(kinship ? { kinship } : {}),
                    paths: paths.map((p) => ({
                        hops: p.hops.length,
                        throughSharedPassages: p.hops.some((h) => h.inferred),
                        chain: p.hops.map((h) => formatHop(h, documents)),
                    })),
                });
            });

            const neighbors = {};
            linked.forEach((l, idx) => {
                const lines = [];
                for (const r of neighborResults[idx].records) {
                    lines.push(r.triples.map((h) => formatHop(h, documents)).join('\n    then '));
                    for (const h of r.triples) evidenceChunks.push(...(h.chunkIds || []).slice(0, 1));
                }
                neighbors[l.mention] = lines;
            });

            // 4. Source passages for the hops (path evidence first).
            const passages = await chunkPassages(graphClient, indexName, evidenceChunks, documents, 8);

            const anyConnection = connections.some((c) => c.found);
            const anyNeighbor = Object.values(neighbors).some((l) => l.length);
            const kinship = connections.filter((c) => c.kinship).map((c) => c.kinship);
            return JSON.stringify({
                // First, so the model does not miss it in a long result.
                ...(kinship.length ? { familyRelationships: kinship } : {}),
                linkedEntities: linked.map((l) => ({ mention: l.mention, matchedAs: l.names })),
                unmatched,
                connections,
                directRelations: neighbors,
                context: passages.length ? formatHits(passages, shown) : '',
                count: connections.filter((c) => c.found).length + passages.length,
                note: (anyConnection || anyNeighbor)
                    ? 'Graph relations are extracted automatically: confirm important hops in the passages (or with search_documents) and cite their pages. ' +
                      '"familyRelationships" are computed exactly from the parent links in the graph (nearest common ancestor, generations on each side). ' +
                      'Use them as the relationship names, giving both the legal and the biological relationship when both are listed; check the parent links in the lines of descent against the text and cite them. ' +
                      'Do not say two people are unrelated when a family relationship is listed. Links "mentioned together" only mean the entities share a passage.'
                    : 'No graph connections found. Search the documents for each pair of entities instead.',
            });
        },
        {
            name: 'explore_relationship',
            description:
                'Use FIRST for relationship questions: how people or entities are related (family, ownership, control, employment, dependency), ' +
                'who or what links X and Y, indirect effects, or everything related to an entity. ' +
                'Pass every entity named in the question (2-5 for connections, 1 to explore one entity). ' +
                'Returns: which graph entities each name matched (abbreviations, aliases and first names resolve automatically); ' +
                'for each pair, their family relationship computed from parent links ("kinship": e.g. first cousin once removed, with the lines of descent) ' +
                'and multi-hop connecting chains with relation labels, dates/details, evidence and page citations; ' +
                'each entity\'s direct relations; and the source passages.',
            schema: z.object({
                entities: z.array(z.string()).min(1).max(5).describe('Entity names from the question, e.g. ["Acme Corp", "Jane Smith", "the 2019 merger"]'),
                relationType: z.string().optional().describe('Only follow this relation label (e.g. PARENT_OF)'),
                hops: z.number().int().min(1).max(5).optional().describe('Maximum chain length between two entities (default 4)'),
            }),
        }
    );
}

export function createCompareDocumentsTool(indexName, { documents = [], graphClient = graph } = {}) {
    return tool(
        async () => {
            if (!graphClient.getDriver()) return JSON.stringify({ error: 'Graph not configured' });
            const docIds = graphDocIds(documents);
            const [docs, shared] = await Promise.all([
                graphClient.listDocuments(indexName, docIds),
                graphClient.findSharedEntities(indexName, docIds),
            ]);
            const nameFor = (id) => (documents || []).find((d) => String(d.documentId) === String(id))?.name ?? id;
            const lines = [];
            lines.push(`Documents in the knowledge graph (${docs.length}):`);
            for (const d of docs) lines.push(`  - ${nameFor(d.documentId)}`);
            lines.push('');
            if (shared.length === 0) {
                lines.push('No shared entities found across documents in the knowledge graph.');
            } else {
                lines.push(`Shared entities across documents (${shared.length}):`);
                for (const e of shared) {
                    lines.push(`  - ${e.name} (${e.type}) — in ${e.docs.map(nameFor).join(', ')}`);
                }
            }
            return JSON.stringify({
                summary: lines.join('\n'),
                documents: docs.map((d) => ({ name: nameFor(d.documentId), documentId: d.documentId })),
                sharedEntities: shared.map((e) => ({ ...e, docs: e.docs.map(nameFor) })),
                count: docs.length,
            });
        },
        {
            name: 'compare_documents',
            description:
                'Find entities/concepts shared across the available documents (from the knowledge graph). ' +
                'Use for "Are these documents related?", "What do they have in common?" or "Which concepts appear in several documents?". ' +
                'Then use explore_relationship on shared entities to see how they connect, and search_documents to compare facts.',
            schema: z.object({}),
        }
    );
}

export function createRelatedEntitiesTool(indexName, { documents = [], graphClient = graph, shown = null } = {}) {
    return tool(
        async ({ entity, relationType }) => {
            if (!graphClient.getDriver()) {
                return JSON.stringify({ error: 'Graph database not configured' });
            }
            const name = (entity || '').trim();
            if (!name) {
                return JSON.stringify({ error: 'entity is required' });
            }
            const docIds = graphDocIds(documents);
            const names = (await graphClient.linkEntities(indexName, name, { documentIds: docIds })).map((e) => e.name);
            if (!names.length) {
                return JSON.stringify({ entity: name, relations: [], context: '', count: 0, message: `No entity matching "${name}" in the knowledge graph.` });
            }
            const params = { names, relationType: normalizeRelationType(relationType), docIds };
            logger.debug('Querying related entities for:', names.join(', '));
            const [relRes, chunkRes] = await Promise.all([
                graphClient.queryGraph(indexName, RELATED_RELATIONS, params),
                graphClient.queryGraph(indexName, ENTITY_PASSAGES, params),
            ]);
            const chunks = (chunkRes.records || []).map((c) => ({
                id: c.id,
                source: sourceName({ documentId: c.documentId }, documents),
                page: c.page,
                pageEnd: c.pageEnd ?? undefined,
                text: c.text,
            }));
            const hops = (relRes.records || []).map((r) => r.hop);
            return JSON.stringify({
                entity: name,
                matchedAs: names,
                relations: hops.map((h) => formatHop(h, documents)),
                context: chunks.length ? formatHits(chunks, shown) : '',
                count: hops.length + chunks.length,
            });
        },
        {
            name: 'get_related_entities',
            description:
                'Everything directly related to one entity (incoming and outgoing relations, with evidence and page citations) ' +
                'plus the passages that mention it. Names match by alias/abbreviation. Optionally filter by relationType.',
            schema: z.object({
                entity: z.string().describe('The entity or concept name to explore'),
                relationType: z.string().optional().describe('Optional relation type filter (e.g. PREREQUISITE, USES)'),
            }),
        }
    );
}

const MATH_NAMES = [
    'abs', 'pow', 'sqrt', 'cbrt', 'exp', 'log', 'log10', 'log2', 'round', 'floor',
    'ceil', 'trunc', 'min', 'max', 'sign', 'PI', 'E',
];
const MATH_FUNCTIONS = MATH_NAMES.filter((n) => n !== 'PI' && n !== 'E');

/**
 * Turn the arithmetic an LLM typically writes into a safe JavaScript expression.
 *
 * - `^` means "power" in ordinary math notation but XOR in JavaScript, which
 *   silently produced wrong compound-interest results. It becomes `**`.
 * - `12%` (a percentage) becomes `(12/100)`; `a % b` stays a remainder.
 * - Thousands separators (`1,541`) would otherwise invoke the comma operator
 *   and silently return the last operand, so they are removed outside of
 *   function arguments, and any other top-level comma is rejected.
 * - Bare `pow(...)`, `sqrt(...)` etc. are mapped onto `Math`.
 *
 * Returns { expression } or { error }.
 */
export function normalizeExpression(input) {
    let expr = String(input ?? '').trim();
    if (!expr) return { error: 'Empty expression' };

    expr = expr
        .replace(/[×xX](?=\s*[\d(])/g, (m, offset, s) => (/[\d)\s]$/.test(s.slice(0, offset)) ? '*' : m))
        .replace(/÷/g, '/')
        .replace(/−/g, '-')
        .replace(/\^/g, '**');

    // Map bare function names (pow, sqrt, ...) onto Math.
    const bare = new RegExp(`(^|[^.\\w])(${MATH_FUNCTIONS.join('|')})\\s*\\(`, 'g');
    expr = expr.replace(bare, (_, pre, name) => `${pre}Math.${name}(`);

    // Percent literals: "12%" or "12 %" not followed by an operand.
    expr = expr.replace(/(\d+(?:\.\d+)?)\s*%(?!\s*[\d(.])/g, '($1/100)');

    // Remove thousands separators outside function-call arguments.
    let out = '';
    const parenStack = [];
    for (let i = 0; i < expr.length; i++) {
        const ch = expr[i];
        if (ch === '(') {
            parenStack.push(/[\w]$/.test(out) ? 'fn' : 'group');
            out += ch;
            continue;
        }
        if (ch === ')') {
            parenStack.pop();
            out += ch;
            continue;
        }
        if (ch === ',') {
            const inFunction = parenStack.includes('fn');
            const groupedNumber = /(^|[^\d.])\d{1,3}(,\d{3})*$/.test(out) && /^\d{3}(?!\d)/.test(expr.slice(i + 1));
            if (!inFunction && groupedNumber) continue; // thousands separator
            if (!inFunction) {
                return { error: 'Unexpected comma. Write numbers without thousands separators (e.g. 1541 not 1,541).' };
            }
        }
        out += ch;
    }

    const stripped = out.replace(new RegExp(`Math\\.(${MATH_NAMES.join('|')})\\b`, 'g'), '');
    if (/Math\./.test(stripped) || !/^[\d\s+\-*/().,%eE]*$/.test(stripped)) {
        return { error: 'Invalid expression. Only numbers, + - * / ** ^ %, parentheses and Math functions are allowed.' };
    }
    return { expression: out };
}

export function createCalculatorTool() {
    return tool(
        async ({ expression }) => {
            const normalized = normalizeExpression(expression);
            if (normalized.error) {
                return JSON.stringify({ expression, error: normalized.error });
            }
            try {
                const fn = new Function('Math', `"use strict"; return (${normalized.expression})`);
                const result = fn(Math);
                if (typeof result !== 'number' || !Number.isFinite(result)) {
                    return JSON.stringify({ expression, error: 'Result is not a finite number' });
                }
                return JSON.stringify({
                    expression,
                    evaluated: normalized.expression,
                    result: Number(result.toFixed(6)),
                });
            } catch (err) {
                return JSON.stringify({ expression, error: `Calculation failed: ${err.message}` });
            }
        },
        {
            name: 'calculate',
            description:
                'Perform mathematical calculations (percentages, totals, differences, ages, durations, growth rates, interest). ' +
                'Use this for any numeric computation. Supports + - * /, powers (** or ^), percentages ("12%" means 0.12), ' +
                'parentheses, and Math functions (pow, sqrt, log, exp, round, min, max, abs). ' +
                'Write numbers without thousands separators. ' +
                'Example: "100000 * 12%" or "100000 * (1 + 0.085) ** 20".',
            schema: z.object({
                expression: z.string().describe('A mathematical expression to evaluate'),
            }),
        }
    );
}