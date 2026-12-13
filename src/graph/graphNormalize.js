// Normalisation of extracted entities and relations, so the same fact always
// becomes the same edge. Relationship answers follow chains of edges; every
// duplicate node, synonym label or reversed edge breaks or corrupts a chain.

// ---------------------------------------------------------------- entity types

const TYPE_SYNONYMS = {
    Company: 'Organization', Organisation: 'Organization', Corporation: 'Organization', Firm: 'Organization',
    Business: 'Organization', Institution: 'Organization', Agency: 'Organization', Bank: 'Organization',
    Charity: 'Organization', Partnership: 'Organization', Trust: 'Organization',
    Individual: 'Person', Human: 'Person', People: 'Person', Character: 'Person',
    Place: 'Location', City: 'Location', Town: 'Location', Village: 'Location', Country: 'Location',
    Region: 'Location', Address: 'Location', Property: 'Location', Building: 'Location',
    Law: 'Regulation', Act: 'Regulation', Statute: 'Regulation', Rule: 'Regulation', Policy: 'Regulation',
    Contract: 'Document', Agreement: 'Document', Will: 'Document', Deed: 'Document', Report: 'Document',
    LegalDocument: 'Document', Certificate: 'Document',
    Meeting: 'Event', Ceremony: 'Event', Incident: 'Event',
    WorkPart: 'Work', Book: 'Work', Publication: 'Work',
};

/** "organization", "ORGANISATION", "legal document" -> "Organization", "Document". */
export function canonicalType(type) {
    const words = String(type || '').trim().split(/[^A-Za-z0-9]+/).filter(Boolean);
    if (words.length === 0) return 'Entity';
    // Keep inner capitals of camelCase ("WorkPart"), lower-case SHOUTING ("PERSON").
    const t = words.map((w) => w[0].toUpperCase() + (w === w.toUpperCase() ? w.slice(1).toLowerCase() : w.slice(1))).join('');
    return TYPE_SYNONYMS[t] || t;
}

// Dates, amounts and percentages are attributes of relations, not entities:
// as nodes they become hubs that "connect" unrelated people ("1998").
const VALUE_TYPES = new Set(['Date', 'Time', 'Year', 'Amount', 'Money', 'Percentage', 'Percent', 'Number',
    'Quantity', 'Value', 'Metric', 'Threshold', 'Duration', 'Age']);

export function isValueType(type) {
    return VALUE_TYPES.has(canonicalType(type));
}

const KIN_AND_ROLE_WORDS = new Set([
    'father', 'mother', 'parent', 'son', 'daughter', 'child', 'children', 'brother', 'sister', 'sibling',
    'husband', 'wife', 'spouse', 'partner', 'grandfather', 'grandmother', 'grandparent', 'grandson',
    'granddaughter', 'grandchild', 'uncle', 'aunt', 'nephew', 'niece', 'cousin', 'widow', 'widower',
    'heir', 'beneficiary', 'executor', 'trustee', 'testator', 'settlor', 'family', 'friend',
]);

/**
 * True for "names" that are really descriptions of unnamed or unidentified
 * people: "Gemma's partner", "eldest grandson", "Grandfather". As Person nodes
 * they wrongly merge different people or float unattached.
 */
export function isDescriptivePersonName(name) {
    const n = String(name || '').trim();
    if (!n) return true;
    if (/['’]s\b/.test(n)) return true; // possessive: "Priya's father"
    if (!/^[\p{Lu}\d]/u.test(n)) return true; // lower case: "eldest grandson"
    const words = n.toLowerCase().split(/\s+/);
    return words.every((w) => KIN_AND_ROLE_WORDS.has(w) || ['the', 'a', 'an', 'his', 'her', 'their', 'eldest', 'youngest', 'late'].includes(w));
}

// ------------------------------------------------------------ relation labels

export function canonicalRelation(type) {
    return String(type || '').trim().toUpperCase().replace(/[^A-Z0-9]+/g, '_').replace(/^_+|_+$/g, '') || 'RELATED_TO';
}

// label -> [canonical label, reversed?, detail to keep (e.g. the gender)]
const RELATION_MAP = {
    PARENT_OF: ['PARENT_OF', false], FATHER_OF: ['PARENT_OF', false, 'father'], MOTHER_OF: ['PARENT_OF', false, 'mother'],
    CHILD_OF: ['PARENT_OF', true], SON_OF: ['PARENT_OF', true, 'son'], DAUGHTER_OF: ['PARENT_OF', true, 'daughter'],
    HAS_CHILD: ['PARENT_OF', false], HAS_PARENT: ['PARENT_OF', true],
    BIOLOGICAL_FATHER_OF: ['BIOLOGICAL_PARENT_OF', false, 'father'], BIOLOGICAL_MOTHER_OF: ['BIOLOGICAL_PARENT_OF', false, 'mother'],
    BIOLOGICAL_CHILD_OF: ['BIOLOGICAL_PARENT_OF', true], BIOLOGICAL_SON_OF: ['BIOLOGICAL_PARENT_OF', true, 'son'],
    BIOLOGICAL_DAUGHTER_OF: ['BIOLOGICAL_PARENT_OF', true, 'daughter'],
    ADOPTED: ['ADOPTED', false], ADOPTED_BY: ['ADOPTED', true], ADOPTIVE_PARENT_OF: ['ADOPTED', false],
    ADOPTIVE_FATHER_OF: ['ADOPTED', false, 'father'], ADOPTIVE_MOTHER_OF: ['ADOPTED', false, 'mother'],
    ADOPTED_CHILD_OF: ['ADOPTED', true], ADOPTED_SON_OF: ['ADOPTED', true, 'son'], ADOPTED_DAUGHTER_OF: ['ADOPTED', true, 'daughter'],
    STEP_PARENT_OF: ['STEP_PARENT_OF', false], STEPFATHER_OF: ['STEP_PARENT_OF', false, 'stepfather'],
    STEPMOTHER_OF: ['STEP_PARENT_OF', false, 'stepmother'], STEP_FATHER_OF: ['STEP_PARENT_OF', false, 'stepfather'],
    STEP_MOTHER_OF: ['STEP_PARENT_OF', false, 'stepmother'], STEPCHILD_OF: ['STEP_PARENT_OF', true],
    STEP_CHILD_OF: ['STEP_PARENT_OF', true], STEPSON_OF: ['STEP_PARENT_OF', true, 'stepson'],
    STEPDAUGHTER_OF: ['STEP_PARENT_OF', true, 'stepdaughter'],
    GRANDPARENT_OF: ['GRANDPARENT_OF', false], GRANDFATHER_OF: ['GRANDPARENT_OF', false, 'grandfather'],
    GRANDMOTHER_OF: ['GRANDPARENT_OF', false, 'grandmother'], GRANDCHILD_OF: ['GRANDPARENT_OF', true],
    GRANDSON_OF: ['GRANDPARENT_OF', true, 'grandson'], GRANDDAUGHTER_OF: ['GRANDPARENT_OF', true, 'granddaughter'],
    UNCLE_OF: ['AUNT_OR_UNCLE_OF', false, 'uncle'], AUNT_OF: ['AUNT_OR_UNCLE_OF', false, 'aunt'],
    NEPHEW_OF: ['AUNT_OR_UNCLE_OF', true, 'nephew'], NIECE_OF: ['AUNT_OR_UNCLE_OF', true, 'niece'],
    ANCESTOR_OF: ['ANCESTOR_OF', false], DESCENDANT_OF: ['ANCESTOR_OF', true],
    SPOUSE_OF: ['SPOUSE_OF', false], MARRIED: ['SPOUSE_OF', false], MARRIED_TO: ['SPOUSE_OF', false],
    HUSBAND_OF: ['SPOUSE_OF', false, 'husband'], WIFE_OF: ['SPOUSE_OF', false, 'wife'],
    DIVORCED: ['DIVORCED_FROM', false], DIVORCED_FROM: ['DIVORCED_FROM', false],
    SIBLING_OF: ['SIBLING_OF', false], BROTHER_OF: ['SIBLING_OF', false, 'brother'], SISTER_OF: ['SIBLING_OF', false, 'sister'],
    HALF_SIBLING_OF: ['HALF_SIBLING_OF', false], HALF_BROTHER_OF: ['HALF_SIBLING_OF', false, 'half-brother'],
    HALF_SISTER_OF: ['HALF_SIBLING_OF', false, 'half-sister'],
    STEP_SIBLING_OF: ['STEP_SIBLING_OF', false], STEPBROTHER_OF: ['STEP_SIBLING_OF', false, 'stepbrother'],
    STEPSISTER_OF: ['STEP_SIBLING_OF', false, 'stepsister'],
    COUSIN_OF: ['COUSIN_OF', false], FIRST_COUSIN_OF: ['COUSIN_OF', false, 'first cousin'],
    SECOND_COUSIN_OF: ['COUSIN_OF', false, 'second cousin'],
    PARTNER_OF: ['PARTNER_OF', false], ENGAGED_TO: ['PARTNER_OF', false, 'engaged'],
    WORKS_FOR: ['EMPLOYED_BY', false], WORKS_AT: ['EMPLOYED_BY', false], EMPLOYS: ['EMPLOYED_BY', true],
    OWNED_BY: ['OWNS', true], SUBSIDIARY: ['SUBSIDIARY_OF', false], PARENT_COMPANY_OF: ['SUBSIDIARY_OF', true],
    HAS_SUBSIDIARY: ['SUBSIDIARY_OF', true],
};

// Relations that read the same in both directions; stored once, in name order.
const SYMMETRIC = new Set(['SPOUSE_OF', 'DIVORCED_FROM', 'SIBLING_OF', 'HALF_SIBLING_OF', 'STEP_SIBLING_OF',
    'COUSIN_OF', 'PARTNER_OF', 'MET', 'KNOWS', 'FRIEND_OF', 'RECONCILED_WITH', 'COLLABORATED_WITH']);

export function isSymmetricRelation(label) {
    return SYMMETRIC.has(label) || /_(SIBLING|COUSIN)_OF$/.test(label);
}

/**
 * The canonical label for a relation type, and whether its direction must be
 * flipped: CHILD_OF(a, b) is stored as PARENT_OF(b, a).
 * @returns {{ type: string, reversed: boolean, detail?: string }}
 */
export function relationLabel(type) {
    const label = canonicalRelation(type);
    const mapped = RELATION_MAP[label];
    if (!mapped) return { type: label, reversed: false };
    const [canonical, reversed, detail] = mapped;
    return { type: canonical, reversed, ...(detail ? { detail } : {}) };
}

/**
 * Normalise one relation: canonical label and direction, symmetric relations
 * in name order, and the label's lost nuance ("father") kept as a detail.
 * @param {{ from: string, to: string, type: string, details?: string[] }} rel
 */
export function normalizeRelation(rel) {
    const { type, reversed, detail } = relationLabel(rel.type);
    let from = reversed ? rel.to : rel.from;
    let to = reversed ? rel.from : rel.to;
    let fromType = reversed ? rel.toType : rel.fromType;
    let toType = reversed ? rel.fromType : rel.toType;
    if (isSymmetricRelation(type) && String(from).localeCompare(String(to)) > 0) {
        [from, to] = [to, from];
        [fromType, toType] = [toType, fromType];
    }
    const details = [...(rel.details || [])];
    if (detail && !details.includes(detail)) details.unshift(detail);
    return { ...rel, from, to, fromType, toType, type, details };
}

/**
 * For relations that cannot hold in both directions (PARENT_OF, OWNS, ...),
 * drop the weaker of two opposite edges: the model sometimes reverses a
 * relation ("X child of Y" read the wrong way), and a parent who is also the
 * child of their child poisons every family chain. The direction supported
 * by more passages wins; ties are kept (no evidence either way).
 */
export function dropContradictions(relations) {
    const key = (r, a, b) => `${r.type}|${a}|${b}`;
    const byKey = new Map(relations.map((r) => [key(r, `${r.from}|${r.fromType}`, `${r.to}|${r.toType}`), r]));
    return relations.filter((r) => {
        if (isSymmetricRelation(r.type)) return true;
        const opposite = byKey.get(key(r, `${r.to}|${r.toType}`, `${r.from}|${r.fromType}`));
        return !opposite || (r.weight || 1) >= (opposite.weight || 1);
    });
}

/** "Camila Mensah (née Reyes; formerly Lacroix)" -> "Camila Mensah". */
export function stripParenthetical(name) {
    const n = String(name || '').replace(/\s*\([^)]*\)\s*/g, ' ').replace(/\s+/g, ' ').trim();
    return n || String(name || '').trim();
}

const PARENTAGE = new Set(['PARENT_OF']);

/**
 * A child has at most two (legal or birth) parents. When extraction gives a
 * child more — usually a misread sentence ("Charles and his sister Beatrice's
 * son Rafael") — keep the parents who are married to each other (or the two
 * best-supported) and drop the others unless more passages support them.
 * Adoptive, biological-only and step parents have their own labels.
 */
export function dropExtraParents(relations) {
    const spouses = new Set(relations
        .filter((r) => r.type === 'SPOUSE_OF' || r.type === 'PARTNER_OF')
        .flatMap((r) => [`${r.from}|${r.to}`, `${r.to}|${r.from}`]));
    const byChild = new Map();
    for (const r of relations) {
        if (!PARENTAGE.has(r.type)) continue;
        if (!byChild.has(r.to)) byChild.set(r.to, []);
        byChild.get(r.to).push(r);
    }
    const drop = new Set();
    for (const parents of byChild.values()) {
        if (parents.length <= 2) continue;
        const sorted = [...parents].sort((a, b) => (b.weight || 1) - (a.weight || 1));
        let keep = null;
        for (let i = 0; i < sorted.length && !keep; i++) {
            for (let j = i + 1; j < sorted.length && !keep; j++) {
                if (spouses.has(`${sorted[i].from}|${sorted[j].from}`)) keep = [sorted[i], sorted[j]];
            }
        }
        keep = keep || sorted.slice(0, 2);
        const floor = Math.min(...keep.map((r) => r.weight || 1));
        for (const r of parents) {
            if (!keep.includes(r) && (r.weight || 1) <= floor) drop.add(r);
        }
    }
    return relations.filter((r) => !drop.has(r));
}

/**
 * BIOLOGICAL_PARENT_OF only carries information when the biological parent
 * differs from the legal one; alongside PARENT_OF for the same two people it
 * is redundant (and makes kinship look "biological-only").
 */
export function dropRedundantParentage(relations) {
    const parent = new Set(relations.filter((r) => r.type === 'PARENT_OF').map((r) => `${r.from}|${r.to}`));
    return relations.filter((r) => !(r.type === 'BIOLOGICAL_PARENT_OF' && parent.has(`${r.from}|${r.to}`)));
}

// Labels that only make sense between two people.
const PERSON_ONLY = new Set(['PARENT_OF', 'ADOPTED', 'BIOLOGICAL_PARENT_OF', 'STEP_PARENT_OF', 'GRANDPARENT_OF',
    'AUNT_OR_UNCLE_OF', 'ANCESTOR_OF', 'SPOUSE_OF', 'DIVORCED_FROM', 'SIBLING_OF', 'HALF_SIBLING_OF',
    'STEP_SIBLING_OF', 'COUSIN_OF', 'PARTNER_OF']);

/**
 * Drop relations whose endpoints cannot have that relation: a family link
 * to something that is not a person ("PARENT_OF Marchetti Collection"), or
 * to a surname used as a person ("Leila Rahimi PARENT_OF Haddad", from
 * "née Haddad").
 */
export function dropImpossibleRelations(relations) {
    const people = relations.flatMap((r) => [[r.from, r.fromType], [r.to, r.toType]]).filter(([, t]) => t === 'Person').map(([n]) => n);
    const full = people.filter((n) => /\s/.test(n));
    const first = new Set(full.map((n) => String(n).split(/\s+/)[0].toLowerCase()));
    const last = new Set(full.map((n) => String(n).split(/\s+/).at(-1).toLowerCase()));
    const surnameOnly = (n) => !/\s/.test(n) && last.has(n.toLowerCase()) && !first.has(n.toLowerCase());
    return relations.filter((r) => {
        if (!PERSON_ONLY.has(r.type)) return true;
        return r.fromType === 'Person' && r.toType === 'Person' && !surnameOnly(r.from) && !surnameOnly(r.to);
    });
}
