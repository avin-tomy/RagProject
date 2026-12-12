import { createExtractionModel } from './config.js';
import { extractEntitiesBatch } from './entityExtractor.js';
import * as graph from './graph.js';
import { buildAliasResolver, findAbbreviationDefinitions } from './graphAliases.js';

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
 * (Concept), "interest rate" (concept), "Repco Home Finance Limited" and
 * "RHFL" do not become disconnected nodes. Names already present in the graph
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

/**
 * Build a knowledge graph for an already-indexed PDF.
 * @param {object} opts
 * @param {string} opts.indexName
 * @param {string} opts.docName
 * @param {Array<{text:string,page:number,pageEnd?:number}>} opts.chunks
 * @param {number} opts.totalPages
 * @param {function} [opts.onProgress] (phase, pct)
 * @param {number} [opts.concurrency=8]
 * @param {number} [opts.batchSize=3]
 */
export async function buildKnowledgeGraph({ indexName, docName, documentId, chunks, totalPages, onProgress, concurrency, batchSize } = {}) {
    const report = typeof onProgress === 'function' ? onProgress : () => {};
    if (!graph.getDriver()) {
        throw new Error('Neo4j is not configured');
    }
    // Refuse new graphs before the database runs out of space, instead of
    // failing half-way through writing one.
    const capacity = await graph.checkCapacity();
    if (!capacity.ok) {
        throw Object.assign(new Error(capacity.message), { code: 'GRAPH_FULL' });
    }
    await graph.clearGraphDocument(indexName, documentId);
    await graph.upsertDocument(indexName, docName, totalPages || 0, documentId);

    const graphChunks = (chunks || []).map((c, i) => ({
        id: `${docName}-${i}`,
        text: c.text || c,
        page: c.page,
        pageEnd: c.pageEnd,
        index: i,
    }));

    await graph.batchUpsertChunks(indexName, docName, graphChunks.map(gc => ({...gc, documentId: documentId || ''})));

    const MIN_CHUNK_LEN = 100;
    const CONC = Number(concurrency) || Number(process.env.GRAPH_CONCURRENCY) || 8;
    const BS = Math.max(1, Number(batchSize) || Number(process.env.GRAPH_BATCH_SIZE) || 3);

    // Raw extraction output per chunk; canonicalized after all batches finish.
    const extracted = [];

    const candidates = graphChunks
        .map((gc, i) => ({ gc, doc: chunks[i], i }))
        .filter(({ doc }) => ((doc?.text || doc) || '').trim().length >= MIN_CHUNK_LEN);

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
    let cursor = 0;
    let doneCount = 0;
    let failedBatches = 0;
    async function worker() {
        while (cursor < batches.length) {
            const batch = batches[cursor++];
            const passages = batch.map((b, j) => `--- Passage ${j + 1} ---\n${String(b.doc?.text || b.doc || '').slice(0, MAX_PASSAGE_CHARS)}`).join('\n\n');
            const prompt = `You are an information extraction engine. Given ${batch.length} passages, extract entities and relations from EACH passage.

Return a JSON object with this shape:
{ "passages": [ { "entities": [{"name":"...","type":"...","description":"...","aliases":["..."]}], "relations": [{"from":"...","fromType":"...","to":"...","toType":"...","type":"RELATION_LABEL","evidence":"..."}] } ] }

The "passages" array must have exactly ${batch.length} objects, one per passage, in order.

Rules:
- Entity types are short nouns (Organization, Person, Concept, Product, Metric, Amount, Date, Location, Regulation, Event, etc.).
- Relation types are specific uppercase verbs (SUBSIDIARY_OF, OWNS_STAKE_IN, PROMOTED_BY, RATED_BY, HAS_RATING, REGULATED_BY, FUNDED_BY, BORROWS_FROM, PARTNER_OF, EMPLOYED_BY, LOCATED_IN, PART_OF, DEPENDS_ON, CAUSES, REQUIRES, DEFINES, USES, etc.). Avoid vague labels like RELATED_TO.
- "from" is the subject and "to" is the object: "Repco Bank holds 37% of RHFL" => from "Repco Bank", type OWNS_STAKE_IN, to "Repco Home Finance Limited".
- Capture relations between entities even when they are expressed across sentences of the same passage, and relations that link an entity to its owners, parents, regulators, counterparties, dependencies, causes and effects.
- Extract at most 15 entities and 15 relations per passage: the most important ones.
- Include numeric values, dates, thresholds, limits, and identifiers as entities only when they are central to a relation; skip incidental numbers.
- Every relation's "from" and "to" must also appear in that passage's "entities".
- Only extract entities actually present. Do not invent.
- Use the most complete name for an entity as "name" (the full company name, not an abbreviation or pronoun) and spell it the same way every time. Put abbreviations and other names used for it in "aliases".${glossary ? `
- Known abbreviations in this document (use the full name as "name"): ${glossary}` : ''}
- "evidence" is a short quote or paraphrase from the passage that supports the relation.
- Empty passage => {"entities":[],"relations":[]}.
- Return valid JSON only (no markdown fences, no commentary).
- Do not include passage text in the output.

Passages:
${passages}`;

            let results = batch.map(() => ({ entities: [], relations: [] }));
            const r = await extractEntitiesBatch(prompt, extractionModel);
            if (Array.isArray(r) && r.length === batch.length) {
                results = r;
            } else if (r && Array.isArray(r.passages) && r.passages.length === batch.length) {
                results = r.passages;
            } else if (r && !Array.isArray(r) && r.entities && batch.length === 1) {
                results = [r];
            } else {
                failedBatches++;
            }

            for (let j = 0; j < batch.length; j++) {
                const data = results[j] || {};
                extracted.push({
                    chunkId: batch[j].gc.id,
                    entities: (Array.isArray(data.entities) ? data.entities : []).filter((e) => e?.name),
                    relations: (Array.isArray(data.relations) ? data.relations : []).filter((rel) => rel?.from && rel?.to && rel?.type),
                });
            }
            doneCount += batch.length;
            const pct = Math.round((doneCount / candidates.length) * 100);
            report('graph', Math.min(95, pct));
            console.log(`  Graph: processed ${Math.min(doneCount, candidates.length)}/${candidates.length} chunks`);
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
    const existing = await graph.listEntityKeys(indexName);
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

    console.log('  Writing entities and relations to Neo4j...');
    await graph.batchUpsertEntities(indexName, allEntities);
    await graph.batchLinkChunkEntities(indexName, chunkEntityLinks);
    const relations = aggregateRelations(allRelations);
    await graph.batchUpsertRelations(indexName, relations, documentId);

    const uniqueEntities = new Set(allEntities.map((e) => `${e.name}||${e.type}`)).size;
    console.log(
        `Graph built: ${uniqueEntities} entities, ${relations.length} relations ` +
        `(${definitions.length} abbreviations resolved) ` +
        `(skipped ${graphChunks.length - candidates.length} short chunks` +
        `${failedBatches ? `, ${failedBatches}/${batches.length} extraction batches failed` : ''}).`
    );
    report('graph', 100);
    report('done', 100);
    return {
        entities: uniqueEntities,
        relations: relations.length,
        failedBatches,
        totalBatches: batches.length,
    };
}
