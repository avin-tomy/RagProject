// Alias / abbreviation resolution for knowledge-graph entities.
//
// Relationship questions are answered by following chains of relations. If
// the same entity appears as "World Health Organization" in one passage and
// "WHO" in another, the chain breaks into two disconnected nodes. This module
// finds such aliases deterministically (definitions like "Full Name (ABBR)"
// and acronym matching) and merges them with the aliases the extraction model
// reports.

const LEADING_NOISE = new Set(['the', 'a', 'an', 'as', 'in', 'of', 'and', 'for', 'by', 'to', 'with', 'from', 'on', 'at', 'its', 'their', 'our', 'this', 'that', 'per']);
const PRONOUNS = new Set(['he', 'him', 'his', 'she', 'her', 'hers', 'it', 'its', 'they', 'them', 'their', 'we', 'us', 'our', 'i', 'me', 'my', 'you', 'your']);
const ACRONYM_STOPWORDS =new Set(['of', 'and', 'the', 'for', 'in', 'on', 'de', 'to', '&', 'at', 'by']);

function words(s) {
    return String(s || '').split(/[\s/]+/).filter(Boolean);
}

function cleanName(name) {
    return String(name || '').replace(/\s+/g, ' ').replace(/^[\s"'“”‘’]+|[\s"'“”‘’.,;:]+$/g, '').trim();
}

export function nameKey(name) {
    return cleanName(name).toLowerCase();
}

/** True for short upper-case tokens such as "WHO", "NASA", "UNESCO", "IBM". */
export function isAcronym(name) {
    const n = cleanName(name);
    return /^[A-Z][A-Z0-9&.-]{1,9}$/.test(n) && /[A-Z].*[A-Z]/.test(n);
}

/**
 * Whether `short` is an acronym of `full`: "WHO" ~ "World Health
 * Organization", "BoE" ~ "Bank of England".
 */
export function acronymMatches(short, full) {
    const letters = cleanName(short).replace(/[^A-Za-z0-9]/g, '').toUpperCase();
    if (letters.length < 2) return false;
    const ws = words(cleanName(full)).map((w) => w.replace(/[^A-Za-z0-9&]/g, '')).filter(Boolean);
    if (ws.length < 2) return false;
    const all = ws.map((w) => w[0].toUpperCase()).join('');
    const content = ws.filter((w) => !ACRONYM_STOPWORDS.has(w.toLowerCase())).map((w) => w[0].toUpperCase()).join('');
    return letters === all || letters === content;
}

/** Aliases worth storing and matching across documents (not "the Company"). */
export function isSpecificAlias(alias) {
    const a = cleanName(alias);
    if (a.length < 2 || a.length > 80) return false;
    if (/^(the|a|an|this|that|it|its|they|we|our)\b/i.test(a)) return false;
    return /[A-Z0-9]/.test(a);
}

/**
 * Find abbreviation definitions in text:
 *   "World Health Organization (WHO)"    -> { full, short: "WHO" }
 *   "Bank of England ("BoE")"             -> { full, short: "BoE" }
 *   "WHO (World Health Organization)"    -> { full, short: "WHO" }
 */
export function findAbbreviationDefinitions(text) {
    const src = String(text || '');
    const found = new Map();

    const add = (full, short) => {
        const f = cleanName(full).replace(/['’]s$/i, ''); // "Organization's (WHO)"
        const s = cleanName(short);
        if (!f || !s || f.toLowerCase() === s.toLowerCase()) return;
        if (!acronymMatches(s, f)) return;
        const key = `${f.toLowerCase()}|${s.toLowerCase()}`;
        if (!found.has(key)) found.set(key, { full: f, short: s });
    };

    // Full Name (ABBR)
    const longThenShort = /((?:[A-Z][\w&'’.-]*|of|and|the|for|in|&)(?:\s+(?:[A-Z][\w&'’.-]*|of|and|the|for|in|&)){1,10})\s*\(\s*(?:hereinafter\s+(?:referred\s+to\s+as\s+)?)?(?:the\s+)?["“']?([A-Z][A-Za-z0-9&.-]{1,11})["”']?\s*\)/g;
    for (const m of src.matchAll(longThenShort)) {
        const ws = words(m[1]);
        const short = m[2];
        // Take the shortest trailing run of words whose acronym matches.
        for (let start = ws.length - 2; start >= 0; start--) {
            const candidate = ws.slice(start);
            if (LEADING_NOISE.has(candidate[0].toLowerCase())) continue;
            if (acronymMatches(short, candidate.join(' '))) {
                add(candidate.join(' '), short);
                break;
            }
        }
    }

    // ABBR (Full Name)
    const shortThenLong = /\b([A-Z][A-Z0-9&.-]{1,9})\s*\(\s*((?:[A-Z][\w&'’.-]*)(?:\s+(?:[A-Z][\w&'’.-]*|of|and|the|for|in|&)){1,10})\s*\)/g;
    for (const m of src.matchAll(shortThenLong)) add(m[2], m[1]);

    return [...found.values()];
}

/**
 * Group entity mentions that refer to the same thing and pick one canonical
 * name and type per group.
 *
 * Sources of evidence, in order of trust:
 *   1. names/aliases already in the graph (other documents),
 *   2. abbreviation definitions found in the document text,
 *   3. aliases reported by the extraction model,
 *   4. acronym matching when exactly one long name fits.
 *
 * @param {Array<{ name: string, type?: string, aliases?: string[] }>} mentions
 * @param {{ existing?: Array<{ name: string, type?: string, aliases?: string[] }>, definitions?: Array<{ full: string, short: string }> }} [options]
 * @returns {(name: string) => { name: string, type: string, aliases: string[] }}
 */
export function buildAliasResolver(mentions, { existing = [], definitions = [], canonicalType = (t) => t || 'Entity' } = {}) {
    const parent = new Map();
    const find = (k) => {
        if (!parent.has(k)) parent.set(k, k);
        let root = k;
        while (parent.get(root) !== root) root = parent.get(root);
        while (parent.get(k) !== root) {
            const next = parent.get(k);
            parent.set(k, root);
            k = next;
        }
        return root;
    };
    const union = (a, b) => {
        const ka = nameKey(a);
        const kb = nameKey(b);
        if (!ka || !kb || ka === kb) return;
        parent.set(find(ka), find(kb));
    };

    const displayCounts = new Map(); // key -> Map(display -> count)
    const typeCounts = new Map();    // key -> Map(type -> count)
    const existingByKey = new Map();
    const note = (name, type, weight = 1) => {
        const k = nameKey(name);
        if (!k) return;
        find(k);
        if (!displayCounts.has(k)) displayCounts.set(k, new Map());
        const d = displayCounts.get(k);
        const display = cleanName(name);
        d.set(display, (d.get(display) || 0) + weight);
        const t = canonicalType(type);
        if (t && t !== 'Entity') {
            if (!typeCounts.has(k)) typeCounts.set(k, new Map());
            typeCounts.get(k).set(t, (typeCounts.get(k).get(t) || 0) + weight);
        }
    };

    // Which entity names claim each alias. An alias claimed by several
    // different names ("the Company", "he", "Mr. Ashcombe" for both father and
    // son) is ambiguous: merging on it would turn different entities into one
    // node and corrupt every relationship chain through them.
    const claims = new Map(); // alias key -> Set of claimant name keys
    for (const e of [...existing, ...mentions]) {
        if (!e?.name) continue;
        for (const a of e.aliases || []) {
            const ak = nameKey(a);
            if (!ak || ak === nameKey(e.name) || PRONOUNS.has(ak)) continue;
            if (!claims.has(ak)) claims.set(ak, new Set());
            claims.get(ak).add(nameKey(e.name));
        }
    }
    const unambiguous = (alias) => {
        const claimants = [...(claims.get(nameKey(alias)) || [])];
        if (claimants.length <= 1) return true;
        // Name variants of one organisation may share its acronym.
        return isAcronym(alias) && claimants.every((c) => acronymMatches(alias, c));
    };

    for (const e of existing) {
        if (!e?.name) continue;
        note(e.name, e.type, 1000);
        existingByKey.set(nameKey(e.name), e);
        for (const a of e.aliases || []) {
            if (!isSpecificAlias(a) || !unambiguous(a)) continue;
            find(nameKey(a));
            union(a, e.name);
        }
    }

    // A surname alone ("Ashcombe") names a family, not a person: as an alias
    // it would merge relatives and link questions about "the Ashcombes" to
    // one of them.
    const surnames = new Set(mentions
        .filter((m) => /^(person|individual|human|people|character)$/i.test(String(m?.type || '').trim()))
        .flatMap((m) => [m.name, ...(m.aliases || [])])
        .map((n) => words(cleanName(n)))
        .filter((w) => w.length >= 2)
        .map((w) => w.at(-1).toLowerCase()));
    const isSurname = (a) => words(cleanName(a)).length === 1 && surnames.has(cleanName(a).toLowerCase());

    for (const m of mentions) {
        if (!m?.name) continue;
        note(m.name, m.type);
        for (const a of m.aliases || []) {
            const ak = nameKey(a);
            if (!ak || PRONOUNS.has(ak) || isSurname(a) || !unambiguous(a)) continue;
            // Generic aliases ("the regulator") only group names inside this
            // document; they are never stored.
            note(a, m.type, 0);
            union(a, m.name);
        }
    }

    const known = new Set(displayCounts.keys());
    for (const { full, short } of definitions) {
        if (known.has(nameKey(full)) || known.has(nameKey(short))) {
            note(full, undefined, 0);
            note(short, undefined, 0);
            union(short, full);
        }
    }

    // Acronym heuristic: an all-caps name joins the single long name it abbreviates.
    const longNames = [...known].filter((k) => words(k).length >= 2);
    for (const k of known) {
        const display = [...(displayCounts.get(k)?.keys() || [])][0] || k;
        if (!isAcronym(display)) continue;
        const matches = longNames.filter((l) => acronymMatches(display, l));
        if (matches.length === 1) union(k, matches[0]);
    }

    // Resolve each group.
    const groups = new Map();
    for (const k of parent.keys()) {
        const root = find(k);
        if (!groups.has(root)) groups.set(root, []);
        groups.get(root).push(k);
    }

    const resolved = new Map();
    for (const members of groups.values()) {
        const existingMember = members.map((k) => existingByKey.get(k)).find(Boolean);
        const candidates = [];
        for (const k of members) {
            for (const [display, count] of displayCounts.get(k) || []) candidates.push({ display, count });
        }
        let name;
        if (existingMember) {
            name = existingMember.name;
        } else {
            // Prefer full names over acronyms and single words ("Marcus
            // Ashcombe" over "Marcus"), then frequency, then length.
            const single = (d) => (words(d).length < 2 ? 1 : 0);
            candidates.sort((a, b) =>
                (isAcronym(a.display) - isAcronym(b.display)) ||
                (single(a.display) - single(b.display)) ||
                (b.count - a.count) ||
                (b.display.length - a.display.length));
            name = candidates[0]?.display || members[0];
        }

        const types = new Map();
        for (const k of members) {
            for (const [t, c] of typeCounts.get(k) || []) types.set(t, (types.get(t) || 0) + c);
        }
        const type = existingMember?.type
            || [...types.entries()].sort((a, b) => b[1] - a[1])[0]?.[0]
            || 'Entity';

        const aliases = [...new Set(candidates.map((c) => c.display))]
            .filter((d) => d.toLowerCase() !== name.toLowerCase() && isSpecificAlias(d));

        for (const k of members) resolved.set(k, { name, type, aliases });
    }

    return (n) => resolved.get(nameKey(n)) ?? { name: cleanName(n), type: 'Entity', aliases: [] };
}

// ------------------------------------------------------ short person names

const isPersonType = (t) => /^(person|individual|human|people|character)$/i.test(String(t || '').trim());

/**
 * Fallback when the model could not resolve a first name (peopleResolver.js):
 * replace a person's first name used alone ("Charles") with the full name of
 * the one person in the whole document who has that first name, so a family
 * is not split into "Charles" and "Charles Ashcombe" nodes. When the document
 * has several people with that first name, the name is left alone: guessing
 * from the nearest full name proved wrong (a passage about one Daniel often
 * mentions another).
 * Titles with a surname ("Mrs. Okafor") are never resolved: a spouse shares
 * the surname. The short form is kept as an alias for entity linking.
 *
 * @param {Array<{ index: number, entities: Array<{name: string, type?: string, aliases?: string[]}>,
 *   relations: Array<{from: string, fromType?: string, to: string, toType?: string}> }>} extracted
 *   per-passage extraction output, `index` = chunk position (modified in place)
 * @param {{ skip?: Set<string> }} [options] lower-case first names not to touch
 * @returns {number} how many short names were resolved
 */
export function resolveShortPersonNames(extracted, { skip = new Set() } = {}) {
    const passages = [...extracted].sort((a, b) => a.index - b.index);
    const isFullName = (n) => words(n).length >= 2;

    // Full person names per passage, and which full names are one person
    // (the model lists married/maiden names as aliases of one entity).
    const parent = new Map();
    const find = (k) => { while (parent.get(k) !== k) k = parent.get(k); return k; };
    const fullNames = new Map(); // chunk index -> Map(key -> display)
    const displayOf = new Map(); // key -> display (first seen)
    for (const p of passages) {
        const names = new Map();
        const note = (n, type) => {
            const display = cleanName(n);
            if (!isPersonType(type) || !isFullName(display)) return null;
            const k = nameKey(display);
            if (!parent.has(k)) parent.set(k, k);
            if (!displayOf.has(k)) displayOf.set(k, display);
            names.set(k, display);
            return k;
        };
        for (const e of p.entities) {
            const own = note(e.name, e.type);
            for (const a of e.aliases || []) {
                const k = note(a, e.type);
                if (own && k && find(k) !== find(own)) parent.set(find(k), find(own));
            }
        }
        for (const r of p.relations) { note(r.from, r.fromType); note(r.to, r.toType); }
        fullNames.set(p.index, names);
    }

    const people = (first, indexes) => {
        const found = new Map(); // person -> one of their full names
        for (const idx of indexes) {
            for (const [k, display] of fullNames.get(idx) || []) {
                if (words(display)[0].toLowerCase() !== first) continue;
                // Prefer the person's main name (the entity name, not an alias).
                const root = find(k);
                const main = displayOf.get(root);
                found.set(root, main && words(main)[0].toLowerCase() === first ? main : display);
            }
        }
        return [...found.values()];
    };
    const all = [...fullNames.keys()];

    let resolved = 0;
    for (const p of passages) {
        const cache = new Map();
        const resolve = (name, type) => {
            const n = cleanName(name);
            if (!isPersonType(type) || !n || isFullName(n) || isAcronym(n) || skip.has(n.toLowerCase())) return name;
            if (!cache.has(n)) {
                const first = n.toLowerCase();
                let result = name;
                const cands = people(first, all);
                if (cands.length === 1) { result = cands[0]; resolved++; }
                cache.set(n, result);
            }
            return cache.get(n);
        };
        for (const e of p.entities) {
            const full = resolve(e.name, e.type);
            if (full !== e.name) {
                e.aliases = [...new Set([...(e.aliases || []), cleanName(e.name)])];
                e.name = full;
            }
        }
        for (const r of p.relations) {
            r.from = resolve(r.from, r.fromType);
            r.to = resolve(r.to, r.toType);
        }
    }
    return resolved;
}
