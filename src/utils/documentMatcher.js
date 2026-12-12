import { normalizeName } from './normalize.js';

const NUMBER_WORDS = {
    one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9, ten: 10,
    first: 1, second: 2, third: 3, fourth: 4, fifth: 5,
};

export function parsePageNumber(text) {
    const m = String(text || '').match(/\bpage\s+(\w+)/i);
    if (!m) return null;
    const w = m[1].toLowerCase();
    if (/^\d+$/.test(w)) return parseInt(w, 10);
    return NUMBER_WORDS[w] || null;
}

// Words that signal the question needs more than one page or document.
const MULTI_PART = /\b(compare|comparison|versus|vs\.?|difference|differ|differs|and|also|both|between|relate|related|relation|relationship|section|chapter|other|previous|next|across|whole|entire|all)\b/i;

/**
 * True only for short questions about exactly one page ("summarize page 4",
 * "what does page 3 say about fees?"). Multi-part or comparative questions
 * must go through normal retrieval so their other parts are not dropped.
 */
export function isSimplePageQuestion(question) {
    const text = String(question || '').trim();
    if (!text) return false;
    const refs = text.match(/\bpages?\s+\w+/gi) || [];
    if (refs.length !== 1 || /\bpages\b/i.test(text)) return false;
    if (text.split(/\s+/).length > 12) return false;
    return !MULTI_PART.test(text);
}

const COMPARATIVE = /\b(compare|comparison|versus|vs\.?|difference|differences|differ|both|each|across|between|common|similar|similarities|all (the )?(documents|files|pdfs|reports))\b/i;

const GENERIC_NAME_WORDS = new Set([
    'pdf', 'the', 'and', 'for', 'doc', 'document', 'file', 'final', 'copy', 'version',
    'draft', 'new', 'old', 'scan', 'scanned', 'page', 'pages',
]);

function stripPdf(n) {
    return n.endsWith('pdf') ? n.slice(0, -3) : n;
}

function nameTokens(name) {
    return String(name || '')
        .toLowerCase()
        .replace(/\.pdf$/i, '')
        .split(/[^a-z0-9]+/)
        .filter((w) => w.length >= 3 && !GENERIC_NAME_WORDS.has(w));
}

function questionTokens(question) {
    return new Set(String(question || '').toLowerCase().split(/[^a-z0-9]+/).filter(Boolean));
}

/**
 * Documents the question explicitly refers to by name. A document counts as
 * referenced when its full name appears in the question, or when all of its
 * distinctive name words (at least two of them for long names) appear as
 * whole words.
 */
export function findReferencedDocuments(question, documents = []) {
    const qNorm = normalizeName(question);
    const qTokens = questionTokens(question);
    return (documents || []).filter((d) => {
        const full = stripPdf(normalizeName(d.name));
        if (full.length >= 4 && qNorm.includes(full)) return true;
        const tokens = nameTokens(d.name);
        if (tokens.length === 0) return false;
        const hits = tokens.filter((t) => qTokens.has(t)).length;
        return hits === tokens.length || hits >= 2;
    });
}

/**
 * Decide whether a question should be restricted to a single document.
 * Only returns a match when exactly one document is clearly named and the
 * question is not comparative; otherwise the search stays across all the
 * selected documents. It never answers on its own (no "did you mean").
 *
 * @returns {{ matched: object | null, referenced: object[], suggestion: null }}
 */
export function matchDocument(question, documents) {
    if (!documents || documents.length === 0) return { matched: null, referenced: [], suggestion: null };

    const referenced = findReferencedDocuments(question, documents);
    const comparative = COMPARATIVE.test(String(question || ''));
    const matched = referenced.length === 1 && !comparative ? referenced[0] : null;
    return { matched, referenced, suggestion: null };
}
