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
