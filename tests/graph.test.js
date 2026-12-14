// Knowledge-graph construction: normalisation, name resolution, kinship, and
// the full pipeline from raw model output to what is written to Neo4j.
import test from 'node:test';
import assert from 'node:assert/strict';
import {
    canonicalType,
    relationLabel,
    normalizeRelation,
    dropContradictions,
    isDescriptivePersonName,
    isValueType,
} from '../src/graph/graphNormalize.js';
import { resolveShortPersonNames, buildAliasResolver } from '../src/graph/graphAliases.js';
import { resolvePeopleWithModel, candidateGroups } from '../src/graph/peopleResolver.js';
import { dropExtraParents, dropRedundantParentage, stripParenthetical } from '../src/graph/graphNormalize.js';
import { buildFamily, describeKinship, kinshipName } from '../src/graph/kinship.js';
import { buildKnowledgeGraph, cleanExtraction, aggregateRelations } from '../src/graph/graphBuilder.js';
import { kinshipSentence, formatHop } from '../src/retrieval/tools.js';

// ------------------------------------------------------------ normalisation

test('entity types are canonical: synonyms, casing and camelCase', () => {
    assert.equal(canonicalType('company'), 'Organization');
    assert.equal(canonicalType('ORGANISATION'), 'Organization');
    assert.equal(canonicalType('individual'), 'Person');
    assert.equal(canonicalType('legal document'), 'Document');
    assert.equal(canonicalType('WorkPart'), 'Work');
    assert.equal(canonicalType('artCollection'), 'ArtCollection');
    assert.equal(canonicalType(''), 'Entity');
});

test('inverse family labels are stored in one direction with their nuance kept', () => {
    assert.deepEqual(relationLabel('child of'), { type: 'PARENT_OF', reversed: true });
    assert.deepEqual(relationLabel('MOTHER_OF'), { type: 'PARENT_OF', reversed: false, detail: 'mother' });
    assert.deepEqual(relationLabel('adopted_by'), { type: 'ADOPTED', reversed: true });
    assert.deepEqual(relationLabel('OWNS_STAKE_IN'), { type: 'OWNS_STAKE_IN', reversed: false });

    const r = normalizeRelation({ from: 'Isabel Quinn', fromType: 'Person', to: 'Marcus Ashcombe', toType: 'Person', type: 'DAUGHTER_OF' });
    assert.deepEqual([r.from, r.type, r.to, r.details], ['Marcus Ashcombe', 'PARENT_OF', 'Isabel Quinn', ['daughter']]);
});

test('symmetric relations are stored once, in name order', () => {
    const a = normalizeRelation({ from: 'Zoe', to: 'Adam', type: 'MARRIED' });
    const b = normalizeRelation({ from: 'Adam', to: 'Zoe', type: 'SPOUSE_OF' });
    assert.deepEqual([a.from, a.type, a.to], ['Adam', 'SPOUSE_OF', 'Zoe']);
    assert.deepEqual(aggregateRelations([{ ...a, chunkId: 'c1' }, { ...b, chunkId: 'c2' }]).map((r) => r.weight), [2]);
});

test('a reversed edge loses to the direction more passages support', () => {
    const rels = aggregateRelations([
        { from: 'Edmund', fromType: 'Person', to: 'Daniel', toType: 'Person', type: 'PARENT_OF', chunkId: 'c1' },
        { from: 'Edmund', fromType: 'Person', to: 'Daniel', toType: 'Person', type: 'PARENT_OF', chunkId: 'c2' },
        { from: 'Daniel', fromType: 'Person', to: 'Edmund', toType: 'Person', type: 'PARENT_OF', chunkId: 'c3' },
        // A tie keeps both: there is no evidence either way.
        { from: 'A', fromType: 'Person', to: 'B', toType: 'Person', type: 'PARENT_OF', chunkId: 'c4' },
        { from: 'B', fromType: 'Person', to: 'A', toType: 'Person', type: 'PARENT_OF', chunkId: 'c5' },
    ]);
    assert.deepEqual(dropContradictions(rels).map((r) => `${r.from}>${r.to}`), ['Edmund>Daniel', 'A>B', 'B>A']);
});

test('descriptions of unnamed people and value types are not entities', () => {
    for (const n of ["Gemma's partner", 'eldest grandson', 'Grandfather', 'the late husband']) assert.equal(isDescriptivePersonName(n), true, n);
    for (const n of ['Charles Ashcombe', 'Isabel', 'Dr. Okafor']) assert.equal(isDescriptivePersonName(n), false, n);
    assert.equal(isValueType('Date'), true);
    assert.equal(isValueType('percentage'), true);
    assert.equal(isValueType('Person'), false);

    const cleaned = cleanExtraction({
        entities: [
            { name: 'Charles Ashcombe', type: 'Person' },
            { name: '1998', type: 'Date' },
            { name: "Gemma's partner", type: 'Person' },
        ],
        relations: [
            { from: 'Charles Ashcombe', fromType: 'Person', to: '1998', toType: 'Date', type: 'HAS_DATE' },
            { from: 'Charles Ashcombe', fromType: 'Person', to: 'Ashcombe Holdings', toType: 'Organization', type: 'OWNS', date: '1998', detail: '35%' },
        ],
    });
    assert.deepEqual(cleaned.entities.map((e) => e.name), ['Charles Ashcombe']);
    assert.deepEqual(cleaned.relations.map((r) => [r.type, r.date, r.detail]), [['OWNS', '1998', '35%']]);
});

// --------------------------------------------------------- short names

test('a first name resolves only when one person in the document has it', () => {
    const extracted = [
        { index: 0, entities: [{ name: 'Charles Ashcombe', type: 'Person' }, { name: 'Daniel Okafor', type: 'Person' }, { name: 'Marcus', type: 'Person', aliases: ['Marcus Ashcombe'] }], relations: [] },
        { index: 1, entities: [{ name: 'Charles', type: 'Person' }, { name: 'Daniel', type: 'Person' }, { name: 'Mrs. Okafor', type: 'Person' }],
            relations: [{ from: 'Charles', fromType: 'Person', to: 'Marcus', toType: 'Person', type: 'PARENT_OF' }] },
        { index: 2, entities: [{ name: 'Daniel Ashcombe-Vance', type: 'Person', aliases: ['Daniel Vance'] }, { name: 'Daniel', type: 'Person' }], relations: [] },
        { index: 7, entities: [{ name: 'Daniel', type: 'Person' }, { name: 'Charles', type: 'Person' }], relations: [] },
    ];
    resolveShortPersonNames(extracted);
    const names = (i) => extracted[i].entities.map((e) => e.name);
    assert.deepEqual(names(0), ['Charles Ashcombe', 'Daniel Okafor', 'Marcus Ashcombe']);
    // Two Daniels nearby: left alone. A spouse shares "Mrs. Okafor"'s surname: left alone.
    assert.deepEqual(names(1), ['Charles Ashcombe', 'Daniel', 'Mrs. Okafor']);
    assert.deepEqual(extracted[1].relations.map((r) => [r.from, r.to]), [['Charles Ashcombe', 'Marcus Ashcombe']]);
    // Even next to "Daniel Ashcombe-Vance": the document has another Daniel,
    // so the model decides (peopleResolver), not the nearest full name.
    assert.deepEqual(names(2), ['Daniel Ashcombe-Vance', 'Daniel']);
    assert.deepEqual(names(3), ['Daniel', 'Charles Ashcombe']);
    assert.ok(extracted[0].entities[2].aliases.includes('Marcus'));
});

// --------------------------------------------------------------- kinship

test('kinship names follow generations to the nearest common ancestor', () => {
    const cases = [
        [0, 1, 'parent'], [0, 3, 'great-grandparent'], [2, 0, 'grandchild'], [1, 1, 'sibling'],
        [1, 2, 'aunt or uncle'], [1, 3, 'great-aunt or great-uncle'], [3, 1, 'great-niece or great-nephew'],
        [2, 2, 'first cousin'], [2, 3, 'first cousin once removed'], [3, 3, 'second cousin'], [2, 4, 'first cousin twice removed'],
    ];
    for (const [a, b, name] of cases) assert.equal(kinshipName(a, b), name, `${a},${b}`);
});

test('kinship is computed from parent edges, with half and adoptive links', () => {
    const family = buildFamily([
        { from: 'Edmund', to: 'Charles', type: 'PARENT_OF' }, { from: 'Margaret', to: 'Charles', type: 'PARENT_OF' },
        { from: 'Edmund', to: 'Daniel', type: 'ADOPTED' }, { from: 'Ruth', to: 'Daniel', type: 'PARENT_OF' },
        { from: 'Charles', to: 'Marcus', type: 'PARENT_OF' }, { from: 'Priya', to: 'Marcus', type: 'PARENT_OF' },
        { from: 'Charles', to: 'Eleanor', type: 'PARENT_OF' }, { from: 'Priya', to: 'Eleanor', type: 'PARENT_OF' },
        { from: 'Marcus', to: 'Isabel', type: 'PARENT_OF' }, { from: 'Eleanor', to: 'Rose', type: 'PARENT_OF' },
        { from: 'Daniel', to: 'Chidi', type: 'PARENT_OF' },
    ]);
    const k = describeKinship(family, 'Isabel', 'Rose');
    assert.equal(k.relation, 'first cousin');
    assert.deepEqual(k.commonAncestors.sort(), ['Charles', 'Priya']);
    assert.deepEqual(k.lineA, ['Isabel', 'Marcus', 'Charles']);
    assert.equal(describeKinship(family, 'Marcus', 'Rose').relation, 'aunt or uncle');
    assert.equal(describeKinship(family, 'Isabel', 'Chidi').relation, 'half first cousin once removed (through adoption)');
    assert.equal(describeKinship(family, 'Isabel', 'Ruth'), null);

    const spouses = new Map([['Ruth', ['Edmund']], ['Edmund', ['Ruth']]]);
    assert.match(kinshipSentence(family, spouses, 'Ruth', 'Marcus'), /Ruth is the spouse of Edmund, who is Marcus's grandparent/);
    assert.match(kinshipSentence(family, spouses, 'Isabel', 'Rose'), /Isabel is Rose's first cousin \(nearest common ancestors: /);
});

test('hops show their dates and details', () => {
    const line = formatHop({ from: 'Charles', relation: 'OWNS', to: 'Holdings', details: ['35%'], dates: ['1998-2011'], pages: [23] });
    assert.equal(line, 'Charles —OWNS (35%; 1998-2011)→ Holdings [Page 23]');
});

// --------------------------------------------------------------- pipeline

function fakeGraphClient() {
    const writes = {};
    const calls = [];
    const write = (name) => async (...args) => { calls.push(name); writes[name] = args; };
    return {
        writes, calls,
        getDriver: () => ({}),
        checkCapacity: async () => ({ ok: true }),
        clearGraphDocument: write('clearGraphDocument'),
        listEntityKeys: async () => [],
        upsertDocument: write('upsertDocument'),
        batchUpsertChunks: write('batchUpsertChunks'),
        batchUpsertEntities: write('batchUpsertEntities'),
        batchLinkChunkEntities: write('batchLinkChunkEntities'),
        batchUpsertRelations: write('batchUpsertRelations'),
    };
}

const passage = (text) => ({ text: `${text} ${'.'.repeat(120)}`, page: 1 });

test('the pipeline turns messy model output into one clean family graph', async () => {
    const replies = [
        // Passage 1: full names; one relation reversed into CHILD_OF form.
        { entities: [{ name: 'Charles Ashcombe', type: 'Person' }, { name: 'Marcus Ashcombe', type: 'person' }, { name: '1952', type: 'Date' }],
          relations: [
              { from: 'Marcus Ashcombe', fromType: 'Person', to: 'Charles Ashcombe', toType: 'Person', type: 'SON_OF', evidence: 'his son Marcus' },
              { from: 'Charles Ashcombe', fromType: 'Person', to: '1952', toType: 'Date', type: 'BORN_IN' },
          ] },
        // Passage 2: first names only, a synonym label, and a qualifier.
        { entities: [{ name: 'Charles', type: 'Person' }, { name: 'Marcus', type: 'Person' }, { name: 'Ashcombe Holdings', type: 'company' }],
          relations: [
              { from: 'Charles', fromType: 'Person', to: 'Marcus', toType: 'Person', type: 'FATHER_OF' },
              { from: 'Marcus', fromType: 'Person', to: 'Ashcombe Holdings', toType: 'Company', type: 'OWNS', detail: '10.5%', date: '2011' },
          ] },
    ];
    let call = 0;
    const resolutionPrompts = [];
    const g = fakeGraphClient();
    const result = await buildKnowledgeGraph({
        tenantKey: 't', documentId: 'doc', chunks: [passage('one'), passage('two')], batchSize: 1, concurrency: 1,
        graphClient: g,
        extract: async (prompt) => {
            if (!prompt.includes('share the first name')) return { passages: [replies[call++]] };
            resolutionPrompts.push(prompt);
            return { same: [], mentions: { M1: 'P1' } }; // "Charles" / "Marcus" in passage 2 are the full-name people
        },
    });

    assert.equal(result.failedPassages, 0);
    assert.equal(resolutionPrompts.length, 2, 'one people-resolution prompt per first name');
    // The old graph is cleared only after extraction, right before writing.
    assert.deepEqual(g.calls, ['clearGraphDocument', 'upsertDocument', 'batchUpsertChunks', 'batchUpsertEntities', 'batchLinkChunkEntities', 'batchUpsertRelations']);

    // Aliases and descriptions are credited to this document, so deleting or
    // rebuilding it removes exactly what it added.
    assert.equal(g.writes.batchUpsertEntities[2], 'doc');
    const entities = new Set(g.writes.batchUpsertEntities[1].map((e) => `${e.name}|${e.type}`));
    assert.deepEqual([...entities].sort(), ['Ashcombe Holdings|Organization', 'Charles Ashcombe|Person', 'Marcus Ashcombe|Person']);

    const relations = g.writes.batchUpsertRelations[1].map((r) => `${r.from} ${r.type} ${r.to} [${r.details.join(',')}|${r.dates.join(',')}] w${r.weight}`);
    assert.deepEqual(relations.sort(), [
        'Charles Ashcombe PARENT_OF Marcus Ashcombe [son,father|] w2',
        'Marcus Ashcombe OWNS Ashcombe Holdings [10.5%|2011] w1',
    ]);
    assert.equal(g.writes.batchUpsertChunks[2][0].id, 'doc-0');
});

test('a failed extraction keeps the previous graph', async () => {
    // Extraction calls return null after their retries fail (an outage).
    const g = fakeGraphClient();
    const failing = buildKnowledgeGraph({
        tenantKey: 't', documentId: 'doc', chunks: [passage('one'), passage('two')], batchSize: 1, graphClient: g,
        extract: async () => null,
    });
    await assert.rejects(failing, /extraction failed for 2 of 2 passages/);
    assert.deepEqual(g.calls, [], 'nothing was cleared or written');
});

// ------------------------------------------------------- person resolution

test('the model resolves name variants and ambiguous first names from context', async () => {
    const extracted = [
        { index: 0, entities: [{ name: 'Daniel Ashcombe-Vance', type: 'Person', description: 'adopted son of Edmund' }, { name: 'Daniel Okafor', type: 'Person' }], relations: [] },
        { index: 1, entities: [{ name: 'Daniel Vance', type: 'Person', description: 'born Daniel Vance, adopted by Edmund' }], relations: [] },
        { index: 2, entities: [{ name: 'Daniel', type: 'Person' }, { name: 'Chidi Ashcombe-Vance', type: 'Person' }],
            relations: [{ from: 'Daniel', fromType: 'Person', to: 'Chidi Ashcombe-Vance', toType: 'Person', type: 'PARENT_OF' }] },
    ];
    const groups = candidateGroups(extracted);
    assert.deepEqual(groups.map((g) => [g.first, g.full, g.mentions.map((m) => m.index)]),
        [['daniel', ['Daniel Ashcombe-Vance', 'Daniel Okafor', 'Daniel Vance'], [2]]]);

    const prompts = [];
    const result = await resolvePeopleWithModel(extracted, async (prompt) => {
        prompts.push(prompt);
        return { same: [['P1', 'P3']], mentions: { M1: 'P3' } };
    });
    assert.match(prompts[0], /P3: "Daniel Vance" — born Daniel Vance, adopted by Edmund/);
    assert.match(prompts[0], /M1: "Daniel" in one passage — relations: PARENT_OF Chidi Ashcombe-Vance/);
    assert.deepEqual([result.merged, result.mentions, [...result.decided]], [1, 1, ['daniel']]);
    assert.equal(extracted[1].entities[0].name, 'Daniel Ashcombe-Vance');
    assert.ok(extracted[1].entities[0].aliases.includes('Daniel Vance'));
    assert.equal(extracted[2].relations[0].from, 'Daniel Ashcombe-Vance', 'the mention maps to the merged person');
    assert.equal(extracted[0].entities[1].name, 'Daniel Okafor', 'the other Daniel is untouched');
});

test('an unclear or failed model reply changes nothing', async () => {
    const extracted = [
        { index: 0, entities: [{ name: 'Ana Kim', type: 'Person' }, { name: 'Ana Reyes', type: 'Person' }], relations: [] },
    ];
    const failed = await resolvePeopleWithModel(extracted, async () => null);
    assert.deepEqual([failed.merged, failed.mentions, failed.decided.size], [0, 0, 0], 'the rule-based fallback runs for this group');
    const invalid = await resolvePeopleWithModel(extracted, async () => ({ same: [['P1', 'P9']], mentions: { M4: 'P1' } }));
    assert.deepEqual([invalid.merged, invalid.mentions], [0, 0]);
    assert.deepEqual(extracted[0].entities.map((e) => e.name), ['Ana Kim', 'Ana Reyes']);
});

test('surnames alone are not aliases, and parentheticals are not part of names', () => {
    const resolve = buildAliasResolver([
        { name: 'Lucy Ashcombe', type: 'Person', aliases: ['Ashcombe', 'Lucy Bramwell'] },
        { name: 'Edmund Ashcombe', type: 'Person' },
    ]);
    assert.deepEqual(resolve('Lucy Ashcombe').aliases, ['Lucy Bramwell']);
    assert.equal(resolve('Ashcombe').name, 'Ashcombe', 'the surname does not resolve to Lucy');
    assert.equal(stripParenthetical('Camila Mensah (née Reyes; formerly Lacroix)'), 'Camila Mensah');
    assert.equal(stripParenthetical('(unknown)'), '(unknown)');
});

test('a child keeps the married pair of parents when extraction gives more', () => {
    const rel = (from, type, to, weight = 1) => ({ from, type, to, weight });
    const kept = dropExtraParents([
        rel('Beatrice', 'PARENT_OF', 'Rafael'), rel('Hector', 'PARENT_OF', 'Rafael'), rel('Charles', 'PARENT_OF', 'Rafael'),
        rel('Beatrice', 'SPOUSE_OF', 'Hector'),
        // Better supported than the pair: kept (the evidence decides, not the rule).
        rel('A', 'PARENT_OF', 'K'), rel('B', 'PARENT_OF', 'K'), rel('C', 'PARENT_OF', 'K', 3), rel('A', 'SPOUSE_OF', 'B'),
    ]);
    const parents = (child) => kept.filter((r) => r.type === 'PARENT_OF' && r.to === child).map((r) => r.from).sort();
    assert.deepEqual(parents('Rafael'), ['Beatrice', 'Hector']);
    assert.deepEqual(parents('K'), ['A', 'B', 'C']);
});

test('a biological-parent edge is dropped when the same parent is already the parent', () => {
    const kept = dropRedundantParentage([
        { from: 'Leila', type: 'PARENT_OF', to: 'Ali' }, { from: 'Leila', type: 'BIOLOGICAL_PARENT_OF', to: 'Ali' },
        { from: 'Rafael', type: 'BIOLOGICAL_PARENT_OF', to: 'Peter' }, { from: 'Thomas', type: 'PARENT_OF', to: 'Peter' },
    ]);
    assert.deepEqual(kept.map((r) => `${r.from} ${r.type} ${r.to}`), ['Leila PARENT_OF Ali', 'Rafael BIOLOGICAL_PARENT_OF Peter', 'Thomas PARENT_OF Peter']);
});

test('the rule-based first-name fallback skips names the model decided', () => {
    const extracted = [
        { index: 0, entities: [{ name: 'Emeka Okonkwo', type: 'Person' }], relations: [] },
        { index: 1, entities: [{ name: 'Emeka', type: 'Person' }], relations: [] },
    ];
    resolveShortPersonNames(extracted, { skip: new Set(['emeka']) });
    assert.equal(extracted[1].entities[0].name, 'Emeka');
    resolveShortPersonNames(extracted);
    assert.equal(extracted[1].entities[0].name, 'Emeka Okonkwo');
});

test('kinship reports legal and biological views, gender, unnamed shared parents and every in-law route', () => {
    const family = buildFamily([
        { from: 'Edmund', to: 'Thomas', type: 'PARENT_OF', details: ['father'] },
        { from: 'Ruth', to: 'Thomas', type: 'PARENT_OF' },
        { from: 'Edmund', to: 'Beatrice', type: 'PARENT_OF' }, { from: 'Margaret', to: 'Beatrice', type: 'PARENT_OF' },
        { from: 'Beatrice', to: 'Rafael', type: 'PARENT_OF' },
        { from: 'Thomas', to: 'Peter', type: 'PARENT_OF', details: ['son'] },
        { from: 'Rafael', to: 'Peter', type: 'BIOLOGICAL_PARENT_OF' },
        { from: 'Rafael', to: 'Diego', type: 'PARENT_OF' }, { from: 'Mei-Lin', to: 'Diego', type: 'PARENT_OF' },
        { from: 'Ingrid', to: 'Peter', type: 'PARENT_OF' },
        // Adaeze and Emeka are siblings; their parents are never named.
        { from: 'Adaeze', to: 'Emeka', type: 'SIBLING_OF' },
        { from: 'Emeka', to: 'Okafor', type: 'PARENT_OF', details: ['son'] },
    ]);
    assert.equal(family.gender.get('Peter'), 'male');
    assert.equal(family.gender.get('Edmund'), 'male');

    const peter = kinshipSentence(family, new Map(), 'Peter', 'Diego');
    assert.match(peter, /^Legally: Peter is Diego's half first cousin once removed .*Counting biological parentage: Peter is Diego's half-brother/);

    const spouses = new Map([['Adaeze', ['Daniel']], ['Daniel', ['Adaeze']]]);
    assert.match(kinshipSentence(family, spouses, 'Okafor', 'Daniel'),
        /Okafor is Adaeze's nephew, and Adaeze is Daniel's spouse \(Okafor → Emeka → the unnamed parent\(s\) of Adaeze and Emeka/);
    assert.equal(describeKinship(family, 'Edmund', 'Peter', { kinds: new Set(['parent', 'adoptive']) }).relation, 'grandfather');
});

test('family labels only connect people, and never a bare surname', async () => {
    const { dropImpossibleRelations } = await import('../src/graph/graphNormalize.js');
    const rel = (from, fromType, type, to, toType) => ({ from, fromType, type, to, toType });
    const kept = dropImpossibleRelations([
        rel('Priya Raghavan', 'Person', 'PARENT_OF', 'Marchetti Collection', 'Work'),
        rel('Leila Rahimi', 'Person', 'PARENT_OF', 'Haddad', 'Person'),
        rel('Farid Haddad', 'Person', 'SIBLING_OF', 'Leila Rahimi', 'Person'),
        rel('Priya Raghavan', 'Person', 'OWNS', 'Marchetti Collection', 'Work'),
        rel('Zara', 'Person', 'PARENT_OF', 'Talia', 'Person'),
    ]);
    assert.deepEqual(kept.map((r) => `${r.from} ${r.type} ${r.to}`), [
        'Farid Haddad SIBLING_OF Leila Rahimi',
        'Priya Raghavan OWNS Marchetti Collection',
        'Zara PARENT_OF Talia',
    ]);
});
