// Deterministic kinship from the graph's parent edges.
//
// Naming a family relationship ("first cousin once removed", "half-sibling",
// "great-aunt") from a chain of hops is easy to get wrong for a language
// model. Given parent edges, it is simple arithmetic: find the nearest common
// ancestors and count the generations on each side.

// Labels that make "from" a parent of "to", and what kind of parentage.
export const PARENT_LABELS = {
    PARENT_OF: 'parent',
    ADOPTED: 'adoptive',
    BIOLOGICAL_PARENT_OF: 'biological',
};

const ORDINALS = ['', 'first', 'second', 'third', 'fourth', 'fifth', 'sixth'];
const TIMES = ['', 'once', 'twice', 'three times', 'four times', 'five times'];

const greats = (n) => 'great-'.repeat(Math.max(0, n));
const pick = (gender, male, female, neutral) => (gender === 'male' ? male : gender === 'female' ? female : neutral);

/**
 * Name the relationship of A to B ("A is B's ...") from the generations
 * between each of them and their nearest common ancestor (0 = the person
 * themself). `gender` is A's, when known.
 */
export function kinshipName(upA, upB, { half = false, gender } = {}) {
    const h = half ? 'half ' : '';
    if (upA === 0 && upB === 0) return 'the same person';
    if (upA === 0) {
        if (upB === 1) return pick(gender, 'father', 'mother', 'parent');
        return `${greats(upB - 2)}${pick(gender, 'grandfather', 'grandmother', 'grandparent')}`;
    }
    if (upB === 0) {
        if (upA === 1) return pick(gender, 'son', 'daughter', 'child');
        return `${greats(upA - 2)}${pick(gender, 'grandson', 'granddaughter', 'grandchild')}`;
    }
    if (upA === 1 && upB === 1) return `${half ? 'half-' : ''}${pick(gender, 'brother', 'sister', 'sibling')}`;
    if (upA === 1) {
        const g = greats(upB - 2);
        return h + pick(gender, `${g}uncle`, `${g}aunt`, `${g}aunt or ${g}uncle`);
    }
    if (upB === 1) {
        const g = greats(upA - 2);
        return h + pick(gender, `${g}nephew`, `${g}niece`, `${g}niece or ${g}nephew`);
    }
    const degree = Math.min(upA, upB) - 1;
    const removed = Math.abs(upA - upB);
    const cousin = `${h}${ORDINALS[degree] || `${degree}th`} cousin`;
    return removed ? `${cousin} ${TIMES[removed] || `${removed} times`} removed` : cousin;
}

// Gender words in relation details ("father", "her son"): which end they describe.
const PARENT_GENDER = [[/\b(father|stepfather)\b/i, 'male'], [/\b(mother|stepmother)\b/i, 'female']];
const CHILD_GENDER = [[/\b(son|stepson)\b/i, 'male'], [/\b(daughter|stepdaughter)\b/i, 'female']];

// Placeholder ancestor for siblings with unnamed parents.
export const UNNAMED_PREFIX = 'the unnamed parent(s) of ';

/**
 * @param {Array<{ from: string, to: string, type: string, details?: string[] }>} edges graph relations
 * @returns {{ parentsOf: Map<string, Array<{ name: string, kind: string }>>, gender: Map<string, string> }}
 */
export function buildFamily(edges) {
    const parentsOf = new Map();
    const votes = new Map(); // name -> Set of genders
    const vote = (name, g) => {
        if (!votes.has(name)) votes.set(name, new Set());
        votes.get(name).add(g);
    };
    for (const e of edges || []) {
        const kind = PARENT_LABELS[e.type] || (e.type === 'STEP_PARENT_OF' ? 'step' : null);
        if (!e.from || !e.to || e.from === e.to) continue;
        const details = (e.details || []).join(' ');
        if (kind) {
            for (const [re, g] of PARENT_GENDER) if (re.test(details)) vote(e.from, g);
            for (const [re, g] of CHILD_GENDER) if (re.test(details)) vote(e.to, g);
        }
        if (!kind || kind === 'step') continue;
        if (!parentsOf.has(e.to)) parentsOf.set(e.to, []);
        const list = parentsOf.get(e.to);
        if (!list.some((p) => p.name === e.from && p.kind === kind)) list.push({ name: e.from, kind });
    }
    // Siblings whose parents the document never names still share them: give
    // each such group one unnamed parent, so nieces, nephews and cousins
    // through them can be computed.
    const sibling = new Map();
    const find = (k) => { while (sibling.get(k) !== k) k = sibling.get(k); return k; };
    for (const e of edges || []) {
        if (e.type !== 'SIBLING_OF' || !e.from || !e.to || e.from === e.to) continue;
        for (const n of [e.from, e.to]) if (!sibling.has(n)) sibling.set(n, n);
        if (find(e.from) !== find(e.to)) sibling.set(find(e.from), find(e.to));
    }
    const groups = new Map();
    for (const n of sibling.keys()) {
        const root = find(n);
        if (!groups.has(root)) groups.set(root, []);
        groups.get(root).push(n);
    }
    for (const members of groups.values()) {
        if (members.length < 2) continue;
        const known = members.map((m) => new Set((parentsOf.get(m) || []).map((p) => p.name)));
        const shareParent = members.every((m, i) => i === 0 || [...known[0]].some((p) => known[i].has(p)));
        if (shareParent) continue;
        const name = `${UNNAMED_PREFIX}${[...members].sort().join(' and ')}`;
        for (const m of members) {
            if (!parentsOf.has(m)) parentsOf.set(m, []);
            parentsOf.get(m).push({ name, kind: 'parent' });
        }
    }

    const gender = new Map([...votes].filter(([, s]) => s.size === 1).map(([n, s]) => [n, [...s][0]]));
    return { parentsOf, gender };
}

/** Ancestors with the fewest generations, and the route there. */
function ancestors(parentsOf, person, maxUp, allowed) {
    const found = new Map([[person, { up: 0, route: [], kinds: [] }]]);
    let frontier = [person];
    for (let up = 1; up <= maxUp && frontier.length; up++) {
        const next = [];
        for (const p of frontier) {
            for (const parent of parentsOf.get(p) || []) {
                if (!allowed.has(parent.kind) || found.has(parent.name)) continue;
                const prev = found.get(p);
                found.set(parent.name, { up, route: [...prev.route, parent.name], kinds: [...prev.kinds, parent.kind] });
                next.push(parent.name);
            }
        }
        frontier = next;
    }
    return found;
}

const ALL_KINDS = new Set(['parent', 'adoptive', 'biological']);
// Legal parentage: birth/registered parents and adoption, not a
// biological-only parent (e.g. a DNA test revealing a different father).
export const LEGAL_KINDS = new Set(['parent', 'adoptive']);

/**
 * How A is related to B by descent (blood, adoption), or null.
 *
 * @param {{ kinds?: Set<string>, maxUp?: number }} [options] parent kinds to follow
 * @returns {null | {
 *   relation: string,           "A is B's <relation>", e.g. "first cousin once removed"
 *   commonAncestors: string[],
 *   lineA: string[],            A, A's parent, ..., common ancestor
 *   lineB: string[],
 *   parentage: string[],        kinds of parent links used: parent / adoptive / biological
 *   generations: number,        total links in both lines
 * }}
 */
export function describeKinship(family, a, b, { kinds = ALL_KINDS, maxUp = 6 } = {}) {
    if (!family || !a || !b) return null;
    const { parentsOf, gender = new Map() } = family;
    const upA = ancestors(parentsOf, a, maxUp, kinds);
    const upB = ancestors(parentsOf, b, maxUp, kinds);

    let best = Infinity;
    for (const [name, x] of upA) {
        const y = upB.get(name);
        if (y) best = Math.min(best, x.up + y.up);
    }
    if (!Number.isFinite(best)) return null;

    // Nearest common ancestors (e.g. both grandparents of two cousins).
    const common = [...upA].filter(([name, x]) => upB.has(name) && x.up + upB.get(name).up === best).map(([name]) => name);
    const [first] = common;
    const x = upA.get(first);
    const y = upB.get(first);

    // Through only one shared parent, it is a "half" relation, when the other
    // parent on each side is known and different.
    let half = false;
    if (x.up > 0 && y.up > 0 && common.length === 1) {
        const childA = x.route.length > 1 ? x.route.at(-2) : a;
        const childB = y.route.length > 1 ? y.route.at(-2) : b;
        const others = (child) => (parentsOf.get(child) || []).filter((p) => p.name !== first && kinds.has(p.kind)).map((p) => p.name);
        const otherA = others(childA);
        const otherB = others(childB);
        half = otherA.length > 0 && otherB.length > 0 && !otherA.some((p) => otherB.includes(p));
    }

    const parentage = [...new Set([...x.kinds, ...y.kinds])];
    let relation = kinshipName(x.up, y.up, { half, gender: gender.get(a) });
    if (parentage.includes('adoptive')) relation += ' (through adoption)';
    else if (parentage.includes('biological')) relation += ' (through a biological, not legal, parent)';
    return { relation, commonAncestors: common, lineA: [a, ...x.route], lineB: [b, ...y.route], parentage, generations: best };
}
