// Person resolution with the model, for the cases rules cannot decide.
//
// Passages are extracted independently, so one person can appear under
// several names: "Daniel" (first name only, while the document has four
// Daniels), "Daniel Vance" (birth name) and "Daniel Ashcombe-Vance" (after
// adoption); "Helene Duval" and "Helene Ashcombe-Vance" (maiden and married).
// Splitting them breaks family chains; merging the wrong ones is worse. The
// model sees each group of people who share a first name, with what the
// document says about them, and decides which names are the same person.

const MAX_FULL_NAMES = 10;
const MAX_MENTIONS = 12;
const MAX_FACTS = 8;

const isPerson = (t) => /^(person|individual|human|people|character)$/i.test(String(t || '').trim());
const clean = (n) => String(n || '').replace(/\s+/g, ' ').trim();
const firstWord = (n) => clean(n).split(' ')[0].toLowerCase();
const isFull = (n) => clean(n).split(' ').length >= 2;

/** What the extraction says about each person, overall and per passage. */
function collectFacts(extracted) {
    const people = new Map(); // name -> { descriptions, facts, count, passages }
    const touch = (name) => {
        const n = clean(name);
        if (!people.has(n)) people.set(n, { descriptions: new Set(), facts: new Set(), count: 0, passages: new Set() });
        return people.get(n);
    };
    for (const p of extracted) {
        for (const e of p.entities) {
            if (!isPerson(e.type)) continue;
            const info = touch(e.name);
            info.count++;
            info.passages.add(p.index);
            if (e.description) info.descriptions.add(e.description);
        }
        for (const r of p.relations) {
            if (isPerson(r.fromType)) touch(r.from).facts.add(`${r.type} ${r.to}`);
            if (isPerson(r.toType)) touch(r.to).facts.add(`${r.from} ${r.type} (this person)`);
        }
    }
    return people;
}

function profile(info) {
    const parts = [];
    if (info.descriptions.size) parts.push([...info.descriptions].slice(0, 2).join('; '));
    if (info.facts.size) parts.push(`relations: ${[...info.facts].slice(0, MAX_FACTS).join(', ')}`);
    return parts.join(' — ') || 'no details';
}

/** Facts about a first-name-only mention in one passage. */
function mentionProfile(passage, name) {
    const facts = [];
    for (const r of passage.relations) {
        if (clean(r.from) === name) facts.push(`${r.type} ${r.to}`);
        if (clean(r.to) === name) facts.push(`${r.from} ${r.type} (this person)`);
    }
    const e = passage.entities.find((x) => clean(x.name) === name);
    const parts = [];
    if (e?.description) parts.push(e.description);
    if (facts.length) parts.push(`relations: ${facts.slice(0, MAX_FACTS).join(', ')}`);
    const others = passage.entities.filter((x) => isPerson(x.type) && clean(x.name) !== name).map((x) => x.name).slice(0, 8);
    if (others.length) parts.push(`others in the passage: ${others.join(', ')}`);
    return parts.join(' — ') || 'no details';
}

/**
 * Groups of possibly-identical people: full names sharing a first name, plus
 * first-name-only mentions (per passage) that rules could not resolve.
 */
export function candidateGroups(extracted) {
    const people = collectFacts(extracted);
    const groups = new Map(); // first word -> { full: [names], mentions: [{ index, name }] }
    const group = (w) => {
        if (!groups.has(w)) groups.set(w, { first: w, full: [], mentions: [] });
        return groups.get(w);
    };
    for (const name of people.keys()) {
        if (isFull(name)) group(firstWord(name)).full.push(name);
    }
    for (const p of extracted) {
        for (const e of p.entities) {
            const n = clean(e.name);
            if (!isPerson(e.type) || isFull(n) || !groups.has(n.toLowerCase())) continue;
            const g = groups.get(n.toLowerCase());
            if (!g.mentions.some((m) => m.index === p.index)) g.mentions.push({ index: p.index, name: n });
        }
    }
    return [...groups.values()]
        .filter((g) => g.full.length >= 2 || (g.full.length >= 1 && g.mentions.length >= 1))
        .map((g) => ({ ...g, full: g.full.slice(0, MAX_FULL_NAMES), mentions: g.mentions.slice(0, MAX_MENTIONS), people }));
}

export function resolutionPrompt(g, passagesByIndex) {
    const lines = g.full.map((n, i) => `P${i + 1}: "${n}" — ${profile(g.people.get(n))}`);
    const mentionLines = g.mentions.map((m, i) => `M${i + 1}: "${m.name}" in one passage — ${mentionProfile(passagesByIndex.get(m.index), m.name)}`);
    return `These people were extracted from one document and share the first name "${g.first}". Some may be the same person under different names (with or without a middle name, a birth, maiden or married surname, a name taken on adoption). Others are different people.

People:
${lines.join('\n')}
${mentionLines.length ? `
First-name-only mentions (decide who each one is):
${mentionLines.join('\n')}
` : ''}
Decide using the descriptions and relations: the same person has compatible family members, generations, roles and dates. A first-name-only mention can be a different person from every P (for example a child who is never given a surname): map it only when its relations fit. When the evidence is not clear, do not merge.

Return JSON only:
{"same": [["P1", "P3"]], "mentions": {"M1": "P2"}}
- "same": groups of P ids that are one person (omit people who are only themselves).
- "mentions": for each M id you can identify, the P id it refers to (omit it if unclear).`;
}

/**
 * Ask the model to resolve ambiguous person names, and rewrite the
 * extraction (in place) with the result.
 *
 * @param {Array<{ index: number, entities: Array, relations: Array }>} extracted
 * @param {(prompt: string) => Promise<object|null>} ask returns the parsed JSON reply, or null
 * @returns {Promise<{ merged: number, mentions: number, decided: Set<string> }>}
 *   `decided`: first names whose group the model answered for (the rule-based
 *   fallback in graphAliases.js handles the others)
 */
export async function resolvePeopleWithModel(extracted, ask) {
    const passagesByIndex = new Map(extracted.map((p) => [p.index, p]));
    const groups = candidateGroups(extracted);
    const renameAll = new Map(); // name -> canonical
    const renameInPassage = new Map(); // `${index}|${name}` -> canonical
    let merged = 0;
    let mentions = 0;
    const decided = new Set();

    await Promise.all(groups.map(async (g) => {
        const reply = await ask(resolutionPrompt(g, passagesByIndex));
        if (!reply || typeof reply !== 'object') return;
        decided.add(g.first);
        const byId = (id) => g.full[Number(String(id).replace(/^P/i, '')) - 1];
        const canonicalOf = new Map();
        for (const ids of Array.isArray(reply.same) ? reply.same : []) {
            const names = [...new Set((Array.isArray(ids) ? ids : []).map(byId).filter(Boolean))];
            if (names.length < 2) continue;
            // The most frequently used full name becomes the node name.
            const canonical = [...names].sort((a, b) => (g.people.get(b).count - g.people.get(a).count) || (b.length - a.length))[0];
            for (const n of names) {
                canonicalOf.set(n, canonical);
                if (n !== canonical) { renameAll.set(n, canonical); merged++; }
            }
        }
        for (const [mid, pid] of Object.entries(reply.mentions && typeof reply.mentions === 'object' ? reply.mentions : {})) {
            const m = g.mentions[Number(String(mid).replace(/^M/i, '')) - 1];
            const target = byId(pid);
            if (!m || !target) continue;
            renameInPassage.set(`${m.index}|${m.name}`, canonicalOf.get(target) || target);
            mentions++;
        }
    }));

    for (const p of extracted) {
        const rename = (name) => {
            const n = clean(name);
            return renameInPassage.get(`${p.index}|${n}`) || renameAll.get(n) || name;
        };
        for (const e of p.entities) {
            const to = rename(e.name);
            if (to !== e.name) {
                e.aliases = [...new Set([...(e.aliases || []), clean(e.name)])];
                e.name = to;
            }
        }
        for (const r of p.relations) {
            r.from = rename(r.from);
            r.to = rename(r.to);
        }
    }
    return { merged, mentions, decided };
}
