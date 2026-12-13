import { createExtractionModel } from '../config.js';
import { extractEntitiesBatch } from './entityExtractor.js';
import * as graph from './graph.js';
import { buildAliasResolver, findAbbreviationDefinitions } from './graphAliases.js';
import { GRAPH_CONCURRENCY } from '../config.js';
import { logger } from '../utils/logger.js';

// Evidence kept per relation (quotes, source chunks).
const MAX_EVIDENCE_PER_RELATION = 5;
const MAX_CHUNKS_PER_RELATION = 10;
// Abbreviation definitions passed to the extraction model as a glossary.
const MAX_GLOSSARY_ENTRIES = 40;

// Upper bound on characters sent per passage. Chunks are ~1600 characters, so
// in practice the whole chunk is read (previously only the first 1000 were).
const MAX_PASSAGE_CHARS = 4000;

export function canonicalType(type) {
    const words = String(type || '').trim().split(/[^A-Za-z0-9]+/).filter(Boolean);
    if (words.length === 0) return 'Entity';
    return words.map((w) => w[0].toUpperCase() + w.slice(1).toLowerCase()).join('');
}

export function canonicalRelation(type) {
    return String(type || '').trim().toUpperCase().replace(/[^A-Z0-9]+/g, '_').replace(/^_+|_+$/g, '') || 'RELATED_TO';
}

/**
 * Decide one display name, type and alias list per entity, so "Interest Rate"
 * (Concept), "interest rate" (concept), "World Health Organization" and
 * "WHO" do not become disconnected nodes. Names already present in the graph
 * (from other documents) win, which links documents together.
 *
 * @param {Array<{name: string, type?: string, aliases?: string[]}>} mentions
 * @param {Array<{name: string, type?: string, aliases?: string[]}>} existing
 * @param {{ definitions?: Array<{ full: string, short: string }> }} [options]
 * @returns {(name: string) => { name: string, type: string, aliases: string[] }}
 */
export function buildEntityCanonicalizer(mentions, existing = [], { definitions = [] } = {}) {
    return buildAliasResolver(mentions, { existing, definitions, canonicalType });
}

/**
 * Split a passage into two halves at the line break (or sentence end) closest
 * to the middle, so neither half cuts a table row or sentence in two.
 */
export function splitPassage(text) {
    const t = String(text || '').trim();
    if (t.length < 200) return [t].filter(Boolean);
    const mid = Math.floor(t.length / 2);
    const candidates = [];
    for (const re of [/\n/g, /\. /g]) {
        for (const m of t.matchAll(re)) candidates.push(m.index + m[0].length);
        if (candidates.length) break;
    }
    const cut = candidates.length
        ? candidates.reduce((best, c) => (Math.abs(c - mid) < Math.abs(best - mid) ? c : best))
        : mid;
    return [t.slice(0, cut).trim(), t.slice(cut).trim()].filter(Boolean);
}

/**
 * Merge relations that connect the same two entities with the same label,
 * keeping their evidence, source chunks and pages (for citations).
 */
export function aggregateRelations(relations) {
    const byKey = new Map();
    for (const r of relations) {
        const key = `${r.from}||${r.fromType}||${r.to}||${r.toType}||${r.type}`;
        if (!byKey.has(key)) {
            byKey.set(key, { from: r.from, fromType: r.fromType, to: r.to, toType: r.toType, type: r.type, evidences: [], chunkIds: [], pages: [] });
        }
        const agg = byKey.get(key);
        const ev = String(r.evidence || '').trim();
        if (ev && !agg.evidences.includes(ev) && agg.evidences.length < MAX_EVIDENCE_PER_RELATION) agg.evidences.push(ev);
        if (r.chunkId && !agg.chunkIds.includes(r.chunkId) && agg.chunkIds.length < MAX_CHUNKS_PER_RELATION) agg.chunkIds.push(r.chunkId);
        for (const p of [r.page, r.pageEnd]) {
            if (typeof p === 'number' && !agg.pages.includes(p)) agg.pages.push(p);
        }
    }
    return [...byKey.values()].map((r) => ({
        ...r,
        evidence: r.evidences[0] || '',
        pages: r.pages.sort((a, b) => a - b),
        weight: r.chunkIds.length || 1,
    }));
}

// Passages shorter than this carry too little to extract.
const MIN_CHUNK_LEN = 100;

/**
 * Build (or rebuild) the knowledge graph of one indexed PDF.
 *
 * @param {{
 *   tenantKey: string,
 *   documentId: string,
 *   chunks: Array<{ text: string, page?: number, pageEnd?: number }>,
 *   totalPages?: number,
 *   onProgress?: (pct: number) => Promise<void> | void,
 *   concurrency?: number,   parallel extraction workers for this build
 *   batchSize?: number,     passages per extraction call
 * }} options
 */
export async function buildKnowledgeGraph({ tenantKey, documentId, chunks, totalPages, onProgress, concurrency, batchSize } = {}) {
    const report = typeof onProgress === 'function' ? onProgress : () => {};
    if (!graph.getDriver()) {
        throw new Error('Neo4j is not connected');
    }
    // Refuse new graphs before the database runs out of space, instead of
    // failing half-way through writing one.
    const capacity = await graph.checkCapacity();
    if (!capacity.ok) {
        throw Object.assign(new Error(capacity.message), { code: 'GRAPH_FULL' });
    }
    await graph.clearGraphDocument(tenantKey, documentId);
    await graph.upsertDocument(tenantKey, documentId, totalPages || 0);

    // Same ids as the Pinecone vectors: "<documentId>-<chunkIndex>".
    const graphChunks = (chunks || []).map((c, i) => ({
        id: `${documentId}-${i}`,
        text: String(c.text || ''),
        page: c.page,
        pageEnd: c.pageEnd,
        index: i,
    }));
    await graph.batchUpsertChunks(tenantKey, documentId, graphChunks);

    // Workers per build; a server-wide limiter caps the total (entityExtractor.js).
    const CONC = Number(concurrency) || GRAPH_CONCURRENCY;
    const BS = Math.max(1, Number(batchSize) || Number(process.env.GRAPH_BATCH_SIZE) || 3);

    // Raw extraction output per chunk; canonicalized after all batches finish.
    const extracted = [];

    const candidates = graphChunks.filter((gc) => gc.text.trim().length >= MIN_CHUNK_LEN);

    const batches = [];
    for (let i = 0; i < candidates.length; i += BS) {
        batches.push(candidates.slice(i, i + BS));
    }

    // Abbreviations defined anywhere in the document ("Full Name (ABBR)") are
    // given to the extraction model so every passage uses the same full name,
    // even passages that only use the abbreviation.
    const definitions = findAbbreviationDefinitions(graphChunks.map((c) => c.text).join('\n'));
    const glossary = definitions.slice(0, MAX_GLOSSARY_ENTRIES)
        .map((d) => `${d.short} = ${d.full}`)
        .join('; ');

    const extractionModel = createExtractionModel();

    function extractionPrompt(items) {
        const passages = items.map((c, j) => `--- Passage ${j + 1} ---\n${c.text.slice(0, MAX_PASSAGE_CHARS)}`).join('\n\n');
        return `You are an information extraction engine. Given ${items.length} passages, extract entities and relations from EACH passage.

Return a JSON object with this shape:
{ "passages": [ { "entities": [{"name":"...","type":"...","description":"...","aliases":["..."]}], "relations": [{"from":"...","fromType":"...","to":"...","toType":"...","type":"RELATION_LABEL","evidence":"..."}] } ] }

The "passages" array must have exactly ${items.length} objects, one per passage, in order.

Rules:
- Entity types are short nouns (Organization, Person, Concept, Product, Metric, Amount, Date, Location, Regulation, Event, etc.).
- Relation types are specific uppercase verbs, for example: people (PARENT_OF, CHILD_OF, SPOUSE_OF, SIBLING_OF, ADOPTED_BY, EMPLOYED_BY, MEMBER_OF), organisations (SUBSIDIARY_OF, OWNS, PARTNER_OF, FUNDED_BY, REGULATED_BY, SUPPLIES), and concepts or events (PART_OF, DEPENDS_ON, CAUSES, REQUIRES, DEFINES, USES, LOCATED_IN, PRECEDES). Avoid vague labels like RELATED_TO.
- "from" is the subject and "to" is the object: "Acme Corp owns 40% of Beta Ltd" => from "Acme Corp", type OWNS, to "Beta Ltd".
- Capture relations between entities even when they are expressed across sentences of the same passage, and relations that link an entity to its owners, parents, regulators, counterparties, dependencies, causes and effects.
- Extract at most 15 entities and 15 relations per passage: the most important ones.
- Include numeric values, dates, thresholds, limits, and identifiers as entities only when they are central to a relation; skip incidental numbers.
- Every relation's "from" and "to" must also appear in that passage's "entities".
- Only extract entities actually present. Do not invent.
- Use the most complete name for an entity as "name" (the full name, not an abbreviation or pronoun) and spell it the same way every time. Put abbreviations and other names that refer only to this entity in "aliases" (not pronouns or generic phrases like "the company").${glossary ? `
- Known abbreviations in this document (use the full name as "name"): ${glossary}` : ''}
- "evidence" is a short quote or paraphrase from the passage that supports the relation.
- Empty passage => {"entities":[],"relations":[]}.
- Return valid JSON only (no markdown fences, no commentary).
- Do not include passage text in the output.

Passages:
${passages}`;
    }

    function parseExtraction(r, n) {
        if (Array.isArray(r) && r.length === n) return r;
        if (r && Array.isArray(r.passages) && r.passages.length === n) return r.passages;
        if (r && !Array.isArray(r) && r.entities && n === 1) return [r];
        return null;
    }

    function record(item, data = {}) {
        extracted.push({
            chunkId: item.id,
            entities: (Array.isArray(data.entities) ? data.entities : []).filter((e) => e?.name),
            relations: (Array.isArray(data.relations) ? data.relations : []).filter((rel) => rel?.from && rel?.to && rel?.type),
        });
    }

    // Very dense passages (family tables, lists of connections) produce
    // replies so long that the model often breaks the JSON. As a last resort,
    // extract each half of the passage separately and merge the results.
    async function extractInHalves(item) {
        const halves = splitPassage(item.text);
        if (halves.length < 2) return null;
        const parts = [];
        for (const half of halves) {
            const r = parseExtraction(
                await extractEntitiesBatch(extractionPrompt([{ ...item, text: half }]), extractionModel, { maxAttempts: 2 }),
                1
            );
            if (r) parts.push(r[0]);
        }
        if (parts.length === 0) return null;
        return {
            entities: parts.flatMap((p) => (Array.isArray(p.entities) ? p.entities : [])),
            relations: parts.flatMap((p) => (Array.isArray(p.relations) ? p.relations : [])),
        };
    }

    let cursor = 0;
    let doneCount = 0;
    let failedPassages = 0;
    async function worker() {
        while (cursor < batches.length) {
            const batch = batches[cursor++];
            const results = parseExtraction(await extractEntitiesBatch(extractionPrompt(batch), extractionModel, { maxAttempts: 3 }), batch.length);
            if (results) {
                batch.forEach((item, j) => record(item, results[j]));
            } else {
                // A multi-passage reply failed (malformed or truncated JSON on
                // dense text): retry each passage on its own so one bad reply
                // does not drop several passages from the graph.
                for (const item of batch) {
                    const single = batch.length > 1
                        ? parseExtraction(await extractEntitiesBatch(extractionPrompt([item]), extractionModel, { maxAttempts: 3 }), 1)
                        : null;
                    const data = single ? single[0] : await extractInHalves(item);
                    if (data) record(item, data);
                    else { failedPassages++; record(item); }
                }
            }
            doneCount += batch.length;
            await report(Math.min(95, Math.round((doneCount / candidates.length) * 100)));
            logger.debug(`  Graph: processed ${Math.min(doneCount, candidates.length)}/${candidates.length} chunks`);
        }
    }
    await Promise.all(Array.from({ length: CONC }, () => worker()));

    // Canonicalize names/types across the whole document and against entities
    // already in the graph from other documents.
    const mentions = extracted.flatMap((x) => [
        ...x.entities.map((e) => ({
            name: e.name,
            type: e.type,
            aliases: Array.isArray(e.aliases) ? e.aliases.filter((a) => typeof a === 'string') : [],
        })),
        ...x.relations.flatMap((rel) => [{ name: rel.from, type: rel.fromType }, { name: rel.to, type: rel.toType }]),
    ]);
    const existing = await graph.listEntityKeys(tenantKey);
    const canon = buildEntityCanonicalizer(mentions, existing, { definitions });
    const chunkById = new Map(graphChunks.map((c) => [c.id, c]));

    const allEntities = [];
    const allRelations = [];
    const chunkEntityLinks = [];
    for (const { chunkId, entities, relations } of extracted) {
        for (const e of entities) {
            const c = canon(e.name);
            allEntities.push({ name: c.name, type: c.type, description: e.description || '', aliases: c.aliases });
            chunkEntityLinks.push({ chunkId, name: c.name, type: c.type });
        }
        for (const rel of relations) {
            const from = canon(rel.from);
            const to = canon(rel.to);
            if (from.name === to.name && from.type === to.type) continue;
            allEntities.push({ ...from, description: '' }, { ...to, description: '' });
            const source = chunkById.get(chunkId);
            // Relation endpoints are mentioned by this chunk too. Linking them
            // keeps them reachable from passages and prevents
            // clearGraphDocument from deleting them as "unreferenced".
            chunkEntityLinks.push({ chunkId, ...from }, { chunkId, ...to });
            allRelations.push({
                from: from.name, fromType: from.type,
                to: to.name, toType: to.type,
                type: canonicalRelation(rel.type),
                evidence: rel.evidence || '',
                chunkId,
                page: source?.page,
                pageEnd: source?.pageEnd,
            });
        }
    }

    await graph.batchUpsertEntities(tenantKey, allEntities);
    await graph.batchLinkChunkEntities(tenantKey, chunkEntityLinks);
    const relations = aggregateRelations(allRelations);
    await graph.batchUpsertRelations(tenantKey, relations, documentId);

    const uniqueEntities = new Set(allEntities.map((e) => `${e.name}||${e.type}`)).size;
    logger.info(
        `Graph built for ${documentId}: ${uniqueEntities} entities, ${relations.length} relations ` +
        `(${definitions.length} abbreviations resolved) ` +
        `(skipped ${graphChunks.length - candidates.length} short chunks` +
        `${failedPassages ? `, ${failedPassages}/${candidates.length} passages could not be extracted` : ''}).`
    );
    await report(100);
    return {
        entities: uniqueEntities,
        relations: relations.length,
        failedPassages,
        totalPassages: candidates.length,
    };
}
