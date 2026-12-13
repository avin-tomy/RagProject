import test from 'node:test';
import assert from 'node:assert/strict';
import {
    findAbbreviationDefinitions,
    acronymMatches,
    isSpecificAlias,
    buildAliasResolver,
} from '../src/graph/graphAliases.js';
import { aggregateRelations, canonicalType } from '../src/graph/graphBuilder.js';
import { createExploreRelationshipTool, pathToHops, formatHop } from '../src/retrieval/tools.js';
import { toolFoundContext } from '../src/retrieval/query.js';
import { entitySearchQuery } from '../src/graph/graph.js';

function silenceConsole(t) {
    const original = console.log;
    console.log = () => {};
    t.after(() => { console.log = original; });
}

// ------------------------------------------------------------ alias detection

test('abbreviation definitions are found in both directions', () => {
    const defs = findAbbreviationDefinitions(
        'Repco Home Finance Limited’s (RHFL) ratings. The Reserve Bank of India ("RBI") and ' +
        'SEBI (Securities and Exchange Board of India) regulate. As of June 2025 (FY2026) nothing.'
    );
    assert.deepEqual(defs, [
        { full: 'Repco Home Finance Limited', short: 'RHFL' },
        { full: 'Reserve Bank of India', short: 'RBI' },
        { full: 'Securities and Exchange Board of India', short: 'SEBI' },
    ]);
});

test('acronym matching and alias filtering', () => {
    assert.equal(acronymMatches('RBI', 'Reserve Bank of India'), true);
    assert.equal(acronymMatches('RHFL', 'Repco Home Finance Limited'), true);
    assert.equal(acronymMatches('ICRA', 'Repco Home Finance Limited'), false);
    assert.equal(isSpecificAlias('RHFL'), true);
    assert.equal(isSpecificAlias('the Company'), false);
});

test('alias resolver merges abbreviations, model aliases and acronyms into one entity', () => {
    const resolve = buildAliasResolver([
        { name: 'Repco Home Finance Limited', type: 'organization' },
        { name: 'RHFL', type: 'Company' },
        { name: 'Repco Home Finance Limited', type: 'Organization' },
        { name: 'National Housing Bank', type: 'Organization', aliases: ['the regulator'] },
        { name: 'NHB' },
        { name: 'Repco Bank', type: 'Organization' },
    ], { canonicalType });
    assert.deepEqual(resolve('rhfl'), { name: 'Repco Home Finance Limited', type: 'Organization', aliases: ['RHFL'] });
    assert.equal(resolve('NHB').name, 'National Housing Bank');
    // Generic aliases group names inside the document but are never stored.
    assert.equal(resolve('the regulator').name, 'National Housing Bank');
    assert.deepEqual(resolve('National Housing Bank').aliases, ['NHB']);
    assert.equal(resolve('Repco Bank').name, 'Repco Bank');
});

test('an alias claimed by different entities never merges them', () => {
    const resolve = buildAliasResolver([
        { name: 'Edward Ashcombe', type: 'Person', aliases: ['Mr. Ashcombe', 'he'] },
        { name: 'Henry Ashcombe', type: 'Person', aliases: ['Mr. Ashcombe', 'he'] },
        { name: 'Acme Holdings', type: 'Organization', aliases: ['the Company'] },
        { name: 'Beta Logistics', type: 'Organization', aliases: ['the Company'] },
        // Name variants of one organisation may still share their acronym.
        { name: 'Repco Home Finance Limited', type: 'Organization', aliases: ['RHFL'] },
        { name: 'Repco Home Finance Ltd', type: 'Organization', aliases: ['RHFL'] },
    ], { canonicalType });
    assert.equal(resolve('Edward Ashcombe').name, 'Edward Ashcombe');
    assert.equal(resolve('Henry Ashcombe').name, 'Henry Ashcombe');
    assert.equal(resolve('Acme Holdings').name, 'Acme Holdings');
    assert.equal(resolve('Beta Logistics').name, 'Beta Logistics');
    assert.equal(resolve('Repco Home Finance Ltd').name, resolve('Repco Home Finance Limited').name);
});

test('existing graph entities win, so documents link to the same node', () => {
    const resolve = buildAliasResolver(
        [{ name: 'RHFL', type: 'Company' }],
        { existing: [{ name: 'Repco Home Finance Limited', type: 'Organization', aliases: ['RHFL'] }], canonicalType }
    );
    assert.equal(resolve('RHFL').name, 'Repco Home Finance Limited');
    assert.equal(resolve('RHFL').type, 'Organization');
});

// ------------------------------------------------------------- provenance

test('relations keep evidence, source chunks and pages', () => {
    const [rel] = aggregateRelations([
        { from: 'A', fromType: 'Org', to: 'B', toType: 'Org', type: 'OWNS_STAKE_IN', evidence: 'A holds 37%', chunkId: 'c1', page: 3 },
        { from: 'A', fromType: 'Org', to: 'B', toType: 'Org', type: 'OWNS_STAKE_IN', evidence: 'A is the promoter', chunkId: 'c4', page: 1, pageEnd: 2 },
    ]);
    assert.deepEqual(rel.evidences, ['A holds 37%', 'A is the promoter']);
    assert.deepEqual(rel.chunkIds, ['c1', 'c4']);
    assert.deepEqual(rel.pages, [1, 2, 3]);
    assert.equal(rel.weight, 2);
});

// --------------------------------------------------------- path formatting

test('co-mention paths become cited "mentioned together" hops', () => {
    const hops = pathToHops(
        [{ entity: 'Repco Bank' }, { chunk: 'c7', page: 3, documentId: 'd1' }, { entity: 'NHB' }, { entity: 'ICRA' }],
        [
            { kind: 'MENTIONS' }, { kind: 'MENTIONS' },
            { kind: 'RELATES_TO', start: 'ICRA', relation: 'RATES', end: 'NHB', pages: [1], chunkIds: ['c1'], documentId: 'd1' },
        ]
    );
    assert.equal(hops.length, 2);
    assert.deepEqual(hops[0], { from: 'Repco Bank', relation: 'MENTIONED_TOGETHER', to: 'NHB', pages: [3], chunkIds: ['c7'], documentId: 'd1', inferred: true });
    const docs = [{ documentId: 'd1', name: 'Report.pdf' }];
    assert.equal(formatHop(hops[1], docs), 'ICRA —RATES→ NHB [Page 1 | Report.pdf]');
    assert.equal(formatHop(hops[0], docs), 'Repco Bank is mentioned together with NHB [Page 3 | Report.pdf]');
});

test('entity search query escapes Lucene syntax and fuzzes long terms', () => {
    assert.equal(entitySearchQuery('Repco (RHFL)'), '"Repco RHFL"^4 OR (Repco~1 AND RHFL)');
    assert.equal(entitySearchQuery('  '), '');
});

// ---------------------------------------------------- explore_relationship

function fakeGraph() {
    const calls = [];
    const triple = (from, relation, to, page, chunk) => ({ from, relation, to, evidence: `${from} ${relation} ${to}`, pages: [page], chunkIds: [chunk], documentId: 'd1' });
    return {
        calls,
        getDriver: () => ({}),
        async linkEntities(_idx, mention) {
            const table = { 'repco bank': ['Repco Bank'], rhfl: ['Repco Home Finance Limited'], icra: ['ICRA Limited'] };
            return (table[mention.toLowerCase()] || []).map((name) => ({ name, type: 'Organization', score: 1 }));
        },
        async queryGraph(_idx, cypher, params) {
            calls.push({ cypher, params });
            if (cypher.includes('allShortestPaths')) {
                if (params.names.includes('Repco Bank') && params.targets.includes('Repco Home Finance Limited')) {
                    return { records: [{ triples: [triple('Repco Bank', 'OWNS_STAKE_IN', 'Repco Home Finance Limited', 3, 'c3')], hops: 1 }] };
                }
                return { records: [] };
            }
            if (cypher.includes('shortestPath(')) {
                // Repco Bank and ICRA only share a passage.
                if (params.names.includes('Repco Bank') && params.targets.includes('ICRA Limited')) {
                    return { records: [{
                        nodes: [{ entity: 'Repco Bank' }, { chunk: 'c8', page: 8, documentId: 'd1' }, { entity: 'ICRA Limited' }],
                        rels: [{ kind: 'MENTIONS' }, { kind: 'MENTIONS' }],
                        length: 2,
                    }] };
                }
                return { records: [] };
            }
            if (cypher.includes('RELATES_TO*1..')) {
                return { records: [{ triples: [triple(params.names[0], 'RELATED', 'X', 1, 'c1')] }] };
            }
            return { records: [] };
        },
        async getChunksByIds(_idx, ids) {
            return ids.map((id) => ({ id, documentId: 'd1', page: Number(id.slice(1)), text: `passage ${id}` }));
        },
    };
}

test('explore_relationship links entities, finds explicit and shared-passage chains, and cites passages', async (t) => {
    silenceConsole(t);
    const g = fakeGraph();
    const tool = createExploreRelationshipTool('idx', { documents: [{ documentId: 'd1', name: 'Report.pdf' }], graphClient: g });
    const out = JSON.parse(await tool.invoke({ entities: ['Repco Bank', 'RHFL', 'ICRA', 'Unknown Corp'] }));

    assert.deepEqual(out.linkedEntities.map((l) => l.matchedAs[0]), ['Repco Bank', 'Repco Home Finance Limited', 'ICRA Limited']);
    assert.deepEqual(out.unmatched, ['Unknown Corp']);

    const bankToRhfl = out.connections.find((c) => c.between[1] === 'RHFL' && c.between[0] === 'Repco Bank');
    assert.equal(bankToRhfl.found, true);
    assert.equal(bankToRhfl.paths[0].throughSharedPassages, false);
    assert.match(bankToRhfl.paths[0].chain[0], /Repco Bank —OWNS_STAKE_IN→ Repco Home Finance Limited \[Page 3 \| Report\.pdf\]/);

    const bankToIcra = out.connections.find((c) => c.between[1] === 'ICRA');
    assert.equal(bankToIcra.found, true);
    assert.equal(bankToIcra.paths[0].throughSharedPassages, true);

    const rhflToIcra = out.connections.find((c) => c.between[0] === 'RHFL' && c.between[1] === 'ICRA');
    assert.equal(rhflToIcra.found, false);

    assert.match(out.context, /\[Page 3 \| Report\.pdf\]\npassage c3/);
    assert.match(out.context, /\[Page 8 \| Report\.pdf\]\npassage c8/);
    assert.equal(toolFoundContext('explore_relationship', out), true);

    // Every query is scoped to the allowed documents.
    assert.ok(g.calls.every((c) => Array.isArray(c.params.docIds) && c.params.docIds[0] === 'd1'));
});

test('explore_relationship reports when nothing in the graph matches', async (t) => {
    silenceConsole(t);
    const tool = createExploreRelationshipTool('idx', { documents: [], graphClient: fakeGraph() });
    const out = JSON.parse(await tool.invoke({ entities: ['Nobody'] }));
    assert.deepEqual(out.unmatched, ['Nobody']);
    assert.equal(toolFoundContext('explore_relationship', out), false);
    assert.match(out.note, /No graph connections found/);
});

test('splitPassage cuts dense passages at the line break nearest the middle', async () => {
    const { splitPassage } = await import('../src/graph/graphBuilder.js');
    const rows = Array.from({ length: 10 }, (_, i) => `Person ${i} | 19${50 + i} | Parent ${i} | Spouse ${i} | Child ${i}`);
    const [a, b] = splitPassage(rows.join('\n'));
    assert.equal(a.split('\n').length, 5);
    assert.equal(b.split('\n').length, 5);
    assert.equal(`${a}\n${b}`, rows.join('\n'));
    assert.deepEqual(splitPassage('short text'), ['short text']);
});
