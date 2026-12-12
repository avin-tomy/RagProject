import { createExtractionModel } from './config.js';
import { extractEntitiesBatch } from './entityExtractor.js';
import * as graph from './graph.js';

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

function cleanName(name) {
    return String(name || '').replace(/\s+/g, ' ').trim();
}

function nameKey(name) {
    return cleanName(name).toLowerCase();
}

/**
 * Decide one display name and one type per entity, so "Interest Rate"
 * (Concept), "interest rate" (concept) and "Interest rate" (Term) become a
 * single node instead of three disconnected ones. Names already present in the
 * graph (from other documents) win, which links documents together.
 *
 * @param {Array<{name: string, type: string}>} mentions
 * @param {Array<{name: string, type: string}>} existing
 * @returns {(name: string) => { name: string, type: string }}
 */
export function buildEntityCanonicalizer(mentions, existing = []) {
    const existingByKey = new Map();
    for (const e of existing) {
        const k = nameKey(e.name);
        if (k && !existingByKey.has(k)) existingByKey.set(k, { name: e.name, type: e.type });
    }

    const stats = new Map();
    for (const m of mentions) {
        const k = nameKey(m.name);
        if (!k) continue;
        if (!stats.has(k)) stats.set(k, { names: new Map(), types: new Map() });
        const s = stats.get(k);
        const n = cleanName(m.name);
        s.names.set(n, (s.names.get(n) || 0) + 1);
        if (m.type && canonicalType(m.type) !== 'Entity') {
            const t = canonicalType(m.type);
            s.types.set(t, (s.types.get(t) || 0) + 1);
        }
    }

    const mostCommon = (map, fallback) => [...map.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? fallback;
    const resolved = new Map();
    for (const [k, s] of stats) {
        resolved.set(k, existingByKey.get(k) ?? {
            name: mostCommon(s.names, k),
            type: mostCommon(s.types, 'Entity'),
        });
    }

    return (name) => resolved.get(nameKey(name)) ?? existingByKey.get(nameKey(name)) ?? { name: cleanName(name), type: 'Entity' };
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
{ "passages": [ { "entities": [{"name":"...","type":"...","description":"..."}], "relations": [{"from":"...","fromType":"...","to":"...","toType":"...","type":"RELATION_LABEL","evidence":"..."}] } ] }

The "passages" array must have exactly ${batch.length} objects, one per passage, in order.

Rules:
- Entity types are short nouns (Organization, Person, Concept, Product, Metric, Amount, Date, Location, Regulation, Event, etc.).
- Relation types are uppercase labels (DEFINES, USES, PREREQUISITE, HAS_RATING, OWNS, PART_OF, etc.).
- Extract at most 12 entities and 12 relations per passage: the most important ones.
- Include numeric values, dates, thresholds, limits, and identifiers as entities only when they are central to a relation; skip incidental numbers.
- Every relation's "from" and "to" must also appear in that passage's "entities".
- Only extract entities actually present. Do not invent.
- Use the most complete common name for an entity (e.g. the full company name rather than a pronoun) and spell it the same way every time.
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
        ...x.entities.map((e) => ({ name: e.name, type: e.type })),
        ...x.relations.flatMap((rel) => [{ name: rel.from, type: rel.fromType }, { name: rel.to, type: rel.toType }]),
    ]);
    const existing = await graph.listEntityKeys(indexName);
    const canon = buildEntityCanonicalizer(mentions, existing);

    const allEntities = [];
    const allRelations = [];
    const chunkEntityLinks = [];
    for (const { chunkId, entities, relations } of extracted) {
        for (const e of entities) {
            const c = canon(e.name);
            allEntities.push({ name: c.name, type: c.type, description: e.description || '' });
            chunkEntityLinks.push({ chunkId, name: c.name, type: c.type });
        }
        for (const rel of relations) {
            const from = canon(rel.from);
            const to = canon(rel.to);
            if (from.name === to.name && from.type === to.type) continue;
            allEntities.push({ ...from, description: '' }, { ...to, description: '' });
            // Relation endpoints are mentioned by this chunk too. Linking them
            // keeps them reachable from passages and prevents
            // clearGraphDocument from deleting them as "unreferenced".
            chunkEntityLinks.push({ chunkId, ...from }, { chunkId, ...to });
            allRelations.push({
                from: from.name, fromType: from.type,
                to: to.name, toType: to.type,
                type: canonicalRelation(rel.type),
                evidence: rel.evidence || '',
            });
        }
    }

    console.log('  Writing entities and relations to Neo4j...');
    await graph.batchUpsertEntities(indexName, allEntities);
    await graph.batchLinkChunkEntities(indexName, chunkEntityLinks);
    await graph.batchUpsertRelations(indexName, allRelations, documentId);

    const uniqueEntities = new Set(allEntities.map((e) => `${e.name}||${e.type}`)).size;
    console.log(
        `Graph built: ${uniqueEntities} entities, ${allRelations.length} relations ` +
        `(skipped ${graphChunks.length - candidates.length} short chunks` +
        `${failedBatches ? `, ${failedBatches}/${batches.length} extraction batches failed` : ''}).`
    );
    report('graph', 100);
    report('done', 100);
    return {
        entities: uniqueEntities,
        relations: allRelations.length,
        failedBatches,
        totalBatches: batches.length,
    };
}
