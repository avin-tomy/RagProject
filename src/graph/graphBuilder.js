import { createExtractionModel, GRAPH_CONCURRENCY } from '../config.js';
import { extractEntitiesBatch } from './entityExtractor.js';
import * as graph from './graph.js';
import { buildAliasResolver, findAbbreviationDefinitions, resolveShortPersonNames } from './graphAliases.js';
import {
    canonicalType,
    canonicalRelation,
    normalizeRelation,
    dropContradictions,
    dropExtraParents,
    dropRedundantParentage,
    dropImpossibleRelations,
    isValueType,
    isDescriptivePersonName,
    stripParenthetical,
} from './graphNormalize.js';
import { resolvePeopleWithModel } from './peopleResolver.js';
import { logger } from '../utils/logger.js';

export { canonicalType, canonicalRelation };

// Evidence kept per relation (quotes, source chunks, qualifiers).
const MAX_EVIDENCE_PER_RELATION = 5;
const MAX_CHUNKS_PER_RELATION = 10;
const MAX_QUALIFIERS_PER_RELATION = 6;
// Abbreviation definitions passed to the extraction model as a glossary.
const MAX_GLOSSARY_ENTRIES = 40;
// Upper bound on characters sent per passage (chunks are ~1600 characters).
const MAX_PASSAGE_CHARS = 4000;
// Passages shorter than this carry too little to extract.
const MIN_CHUNK_LEN = 100;
// Passages per extraction call. A reasoning model spends roughly the same
// 20-30k reasoning tokens per call however many passages it gets, and the
// provider's token throughput bounds build time, so fewer calls are faster
// (1 per call took 45 min for 66 passages, 2 per call 12 min). More than 2
// pushes reasoning plus JSON past the 32k output limit and truncates replies.
const DEFAULT_BATCH_SIZE = 2;

/**
 * Decide one display name, type and alias list per entity, so "Interest Rate"
 * (Concept), "interest rate" (concept), "World Health Organization" and
 * "WHO" do not become disconnected nodes. Names already present in the graph
 * (from other documents) win, which links documents together.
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

function addUnique(list, value, max) {
    const v = String(value ?? '').trim();
    if (v && !list.includes(v) && list.length < max) list.push(v);
}

/**
 * Merge relations that connect the same two entities with the same label,
 * keeping their evidence, source chunks, pages, dates and details.
 */
export function aggregateRelations(relations) {
    const byKey = new Map();
    for (const r of relations) {
        const key = `${r.from}||${r.fromType}||${r.to}||${r.toType}||${r.type}`;
        if (!byKey.has(key)) {
            byKey.set(key, {
                from: r.from, fromType: r.fromType, to: r.to, toType: r.toType, type: r.type,
                evidences: [], chunkIds: [], pages: [], dates: [], details: [],
            });
        }
        const agg = byKey.get(key);
        addUnique(agg.evidences, r.evidence, MAX_EVIDENCE_PER_RELATION);
        addUnique(agg.chunkIds, r.chunkId, MAX_CHUNKS_PER_RELATION);
        addUnique(agg.dates, r.date, MAX_QUALIFIERS_PER_RELATION);
        for (const d of [...(r.details || []), r.detail]) addUnique(agg.details, d, MAX_QUALIFIERS_PER_RELATION);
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

export function extractionPrompt(items, glossary = '') {
    const passages = items.map((c, j) => `--- Passage ${j + 1} ---\n${c.text.slice(0, MAX_PASSAGE_CHARS)}`).join('\n\n');
    return `You build a knowledge graph from document passages. For EACH of the ${items.length} passages below, list the named entities in it and the relations between them.

Return JSON only (no markdown, no commentary):
{ "passages": [ { "entities": [ENTITY, ...], "relations": [RELATION, ...] } ] }
with exactly ${items.length} passage objects, in passage order. An empty passage is {"entities":[],"relations":[]}.
ENTITY = {"name": "...", "type": "...", "description": "...", "aliases": ["..."]}
RELATION = {"from": "...", "fromType": "...", "type": "LABEL", "to": "...", "toType": "...", "date": "...", "detail": "...", "evidence": "..."}

Entities
- Only specific, named things: people, organisations, places, documents (a will, a trust deed, a contract), events, products, laws, named concepts.
- type: one of Person, Organization, Location, Document, Event, Product, Regulation, Concept (another short noun only if none fits).
- name: the most complete name for the entity — "Charles Ashcombe", not "Charles", "he" or "the founder". If the passage uses only a first name or a pronoun and makes clear who is meant, use the full name. Spell each name the same way every time.
- aliases: other names of this same entity only: maiden or married names, nicknames, abbreviations, the first name alone. Never pronouns or generic phrases ("the company", "her father").
- description: a short phrase with identifying facts (role, birth and death years, nationality).
- Do NOT create entities for dates, years, amounts, percentages or ages — put them in a relation's "date" or "detail". Do NOT create entities for unnamed people described only by their role ("Gemma's partner", "the eldest grandson").

Relations
- type: a specific UPPERCASE label that reads "from LABEL to": "Acme Corp owns 40% of Beta Ltd" => {"from": "Acme Corp", "type": "OWNS", "to": "Beta Ltd", "detail": "40%"}.
- Family relations use ONLY these labels:
  PARENT_OF (from the parent to the child; never write CHILD_OF, SON_OF or DAUGHTER_OF),
  ADOPTED (from the adoptive parent to the adopted child), STEP_PARENT_OF (from step-parent to stepchild),
  BIOLOGICAL_PARENT_OF (only when the text says the biological parent is a different person from the legal or presumed parent; never in addition to PARENT_OF for the same two people),
  SPOUSE_OF (current or past marriage; put "divorced 2001" or "widowed" in detail), PARTNER_OF,
  SIBLING_OF, HALF_SIBLING_OF, STEP_SIBLING_OF, GRANDPARENT_OF (from grandparent to grandchild), COUSIN_OF.
  Before writing PARENT_OF, check: is "from" really the older generation?
- Other examples: EMPLOYED_BY, MEMBER_OF, FOUNDED, OWNS, SUBSIDIARY_OF, FUNDED_BY, REGULATED_BY, BEQUEATHED_TO (from the person who died to the beneficiary), INHERITED (from the heir to what they inherited), TRUSTEE_OF, EXECUTOR_OF, BENEFICIARY_OF, LOCATED_IN, PART_OF, CAUSES, REQUIRES. Avoid vague labels such as RELATED_TO.
- date: when it happened or held, if the passage says ("12 March 2004", "1998-2011").
- detail: amounts, shares, conditions or the exact kind of relation, if the passage says ("35%", "£250,000", "father", "acknowledged by deed", "divorced 2001").
- evidence: a short exact quote from the passage that states the relation.
- Include relations stated across different sentences of the passage. Every relation's "from" and "to" must be entities of that passage.
- State only what the passage says; do not infer relations it does not state.
- At most 20 entities and 25 relations per passage: the most important ones.${glossary ? `
- Known abbreviations in this document (use the full name as "name"): ${glossary}` : ''}

Passages:
${passages}`;
}

function parseExtraction(r, n) {
    if (Array.isArray(r) && r.length === n) return r;
    if (r && Array.isArray(r.passages) && r.passages.length === n) return r.passages;
    if (r && !Array.isArray(r) && r.entities && n === 1) return [r];
    return null;
}

const text = (v) => (typeof v === 'string' ? v.trim() : (typeof v === 'number' ? String(v) : ''));

/** Clean one passage's raw extraction: drop value nodes and pseudo-people. */
export function cleanExtraction(data = {}) {
    const isNoise = (name, type) => isValueType(type) || (canonicalType(type) === 'Person' && isDescriptivePersonName(name));
    const entities = (Array.isArray(data.entities) ? data.entities : [])
        .filter((e) => text(e?.name) && !isNoise(e.name, e.type))
        .map((e) => ({
            name: canonicalType(e.type) === 'Person' ? stripParenthetical(text(e.name)) : text(e.name),
            type: e.type,
            description: text(e.description),
            aliases: Array.isArray(e.aliases) ? e.aliases.map(text).filter(Boolean) : [],
        }));
    const relations = (Array.isArray(data.relations) ? data.relations : [])
        .filter((r) => text(r?.from) && text(r?.to) && text(r?.type))
        .filter((r) => !isNoise(r.from, r.fromType) && !isNoise(r.to, r.toType))
        .map((r) => ({
            from: canonicalType(r.fromType) === 'Person' ? stripParenthetical(text(r.from)) : text(r.from),
            fromType: r.fromType,
            to: canonicalType(r.toType) === 'Person' ? stripParenthetical(text(r.to)) : text(r.to),
            toType: r.toType,
            type: text(r.type),
            date: text(r.date), detail: text(r.detail), evidence: text(r.evidence),
        }));
    return { entities, relations };
}

/**
 * Build (or rebuild) the knowledge graph of one indexed PDF.
 *
 * The document's previous graph is replaced only after extraction finished,
 * so a failed rebuild (model outage, rate limits) keeps the old graph.
 *
 * @param {{
 *   tenantKey: string,
 *   documentId: string,
 *   chunks: Array<{ text: string, page?: number, pageEnd?: number }>,
 *   totalPages?: number,
 *   onProgress?: (pct: number) => Promise<void> | void,
 *   concurrency?: number,   parallel extraction workers for this build
 *   batchSize?: number,     passages per extraction call
 *   extract?: (prompt: string, options: object) => Promise<object|null>,  (tests)
 *   graphClient?: object,   the graph module (tests pass a fake)
 * }} options
 */
export async function buildKnowledgeGraph({ tenantKey, documentId, chunks, totalPages, onProgress, concurrency, batchSize, extract, graphClient = graph } = {}) {
    const g = graphClient;
    const report = typeof onProgress === 'function' ? onProgress : () => {};
    if (!g.getDriver()) throw new Error('Neo4j is not connected');
    // Refuse new graphs before the database runs out of space, instead of
    // failing half-way through writing one.
    const capacity = await g.checkCapacity();
    if (!capacity.ok) throw Object.assign(new Error(capacity.message), { code: 'GRAPH_FULL' });

    // Same ids as the Pinecone vectors: "<documentId>-<chunkIndex>".
    const graphChunks = (chunks || []).map((c, i) => ({
        id: `${documentId}-${i}`,
        text: String(c.text || ''),
        page: c.page,
        pageEnd: c.pageEnd,
        index: i,
    }));
    const candidates = graphChunks.filter((gc) => gc.text.trim().length >= MIN_CHUNK_LEN);

    // Abbreviations defined anywhere in the document ("Full Name (ABBR)") are
    // given to the model so passages that only use the abbreviation still
    // name the entity in full.
    const definitions = findAbbreviationDefinitions(graphChunks.map((c) => c.text).join('\n'));
    const glossary = definitions.slice(0, MAX_GLOSSARY_ENTRIES).map((d) => `${d.short} = ${d.full}`).join('; ');

    // ---- 1. Extraction ------------------------------------------------------
    const model = extract ? null : createExtractionModel();
    const run = (items, maxAttempts) => (extract
        ? extract(extractionPrompt(items, glossary), { maxAttempts })
        : extractEntitiesBatch(extractionPrompt(items, glossary), model, { maxAttempts }));

    const extracted = [];
    const record = (item, data) => extracted.push({ chunkId: item.id, index: item.index, ...cleanExtraction(data) });

    // Very dense passages produce replies so long that the model breaks the
    // JSON. As a last resort, extract each half separately and merge.
    async function extractInHalves(item) {
        const halves = splitPassage(item.text);
        if (halves.length < 2) return null;
        const parts = [];
        for (const half of halves) {
            const r = parseExtraction(await run([{ ...item, text: half }], 2), 1);
            if (r) parts.push(r[0]);
        }
        if (!parts.length) return null;
        return {
            entities: parts.flatMap((p) => (Array.isArray(p.entities) ? p.entities : [])),
            relations: parts.flatMap((p) => (Array.isArray(p.relations) ? p.relations : [])),
        };
    }

    const BS = Math.max(1, Number(batchSize) || Number(process.env.GRAPH_BATCH_SIZE) || DEFAULT_BATCH_SIZE);
    const batches = [];
    for (let i = 0; i < candidates.length; i += BS) batches.push(candidates.slice(i, i + BS));

    let cursor = 0;
    let doneCount = 0;
    let failedPassages = 0;
    async function worker() {
        while (cursor < batches.length) {
            const batch = batches[cursor++];
            const results = parseExtraction(await run(batch, 3), batch.length);
            if (results) {
                batch.forEach((item, j) => record(item, results[j]));
            } else {
                // Retry each passage on its own so one bad reply does not drop
                // several passages, then in halves.
                for (const item of batch) {
                    const single = batch.length > 1 ? parseExtraction(await run([item], 3), 1) : null;
                    const data = single ? single[0] : await extractInHalves(item);
                    if (data) record(item, data);
                    else { failedPassages++; record(item, {}); }
                }
            }
            doneCount += batch.length;
            await report(Math.min(90, Math.round((doneCount / Math.max(1, candidates.length)) * 90)));
        }
    }
    // Workers per build; a server-wide limiter caps the total (entityExtractor.js).
    await Promise.all(Array.from({ length: Number(concurrency) || GRAPH_CONCURRENCY }, () => worker()));

    // Mostly failed (model outage, rate limits): keep the previous graph
    // rather than replacing it with a nearly empty one.
    if (candidates.length && failedPassages > candidates.length / 2) {
        throw Object.assign(
            new Error(`entity extraction failed for ${failedPassages} of ${candidates.length} passages (model errors or rate limits)`),
            { code: 'EXTRACTION_FAILED' }
        );
    }

    // ---- 2. Names, labels, directions --------------------------------------
    // The model decides who first-name-only mentions and name variants
    // (maiden, married, adoptive names) are, from what the document says
    // about each person. Where it could not answer, a first name used by one
    // person only in the whole document is resolved by rule.
    const people = await resolvePeopleWithModel(extracted, (prompt) => (extract
        ? extract(prompt, { maxAttempts: 2 })
        : extractEntitiesBatch(prompt, model, { maxAttempts: 2 })));
    const shortNamesResolved = resolveShortPersonNames(extracted, { skip: people.decided });

    // Replace the previous graph of this document only now that extraction
    // succeeded. Entities still used by other documents survive the clear and
    // keep their names below, which links documents together.
    await g.clearGraphDocument(tenantKey, documentId);
    const existing = await g.listEntityKeys(tenantKey);
    const mentions = extracted.flatMap((x) => [
        ...x.entities,
        ...x.relations.flatMap((r) => [{ name: r.from, type: r.fromType }, { name: r.to, type: r.toType }]),
    ]);
    const canon = buildEntityCanonicalizer(mentions, existing, { definitions });
    const chunkById = new Map(graphChunks.map((c) => [c.id, c]));

    const allEntities = [];
    const allRelations = [];
    const chunkEntityLinks = [];
    for (const { chunkId, entities, relations } of extracted) {
        for (const e of entities) {
            const c = canon(e.name);
            allEntities.push({ name: c.name, type: c.type, description: e.description, aliases: c.aliases });
            chunkEntityLinks.push({ chunkId, name: c.name, type: c.type });
        }
        for (const rel of relations) {
            const from = canon(rel.from);
            const to = canon(rel.to);
            if (from.name === to.name && from.type === to.type) continue;
            allEntities.push({ ...from, description: '' }, { ...to, description: '' });
            // Relation endpoints are mentioned by this chunk too: this keeps
            // them reachable from passages and safe from orphan cleanup.
            chunkEntityLinks.push({ chunkId, ...from }, { chunkId, ...to });
            const source = chunkById.get(chunkId);
            allRelations.push(normalizeRelation({
                from: from.name, fromType: from.type,
                to: to.name, toType: to.type,
                type: rel.type,
                date: rel.date,
                details: rel.detail ? [rel.detail] : [],
                evidence: rel.evidence,
                chunkId,
                page: source?.page,
                pageEnd: source?.pageEnd,
            }));
        }
    }
    const aggregated = aggregateRelations(dropImpossibleRelations(allRelations));
    const relations = dropExtraParents(dropRedundantParentage(dropContradictions(aggregated)));

    // ---- 3. Write -----------------------------------------------------------
    await g.upsertDocument(tenantKey, documentId, totalPages || 0);
    await g.batchUpsertChunks(tenantKey, documentId, graphChunks);
    await g.batchUpsertEntities(tenantKey, allEntities, documentId);
    await g.batchLinkChunkEntities(tenantKey, chunkEntityLinks);
    await g.batchUpsertRelations(tenantKey, relations, documentId);

    const uniqueEntities = new Set(allEntities.map((e) => `${e.name}||${e.type}`)).size;
    logger.info(
        `Graph built for ${documentId}: ${uniqueEntities} entities, ${relations.length} relations ` +
        `(${definitions.length} abbreviations, ${shortNamesResolved + people.mentions} short names resolved, ` +
        `${people.merged} name variants merged, ` +
        `${aggregated.length - relations.length} contradicting or extra parent edges dropped` +
        `${failedPassages ? `, ${failedPassages}/${candidates.length} passages could not be extracted` : ''}).`
    );
    await report(100);
    return { entities: uniqueEntities, relations: relations.length, failedPassages, totalPassages: candidates.length };
}
