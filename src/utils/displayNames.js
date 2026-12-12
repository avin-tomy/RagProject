/**
 * Give every PDF of a user a unique display name. The oldest upload keeps its
 * file name; later uploads with the same name (case-insensitive) become
 * "name (2).pdf", "name (3).pdf", ... in upload order. Without this, two
 * uploads of "report.pdf" could not be told apart by the agent or the user.
 *
 * @param {Array<{ _id: any, originalName: string, createdAt?: Date|string }>} pdfs
 * @returns {Map<string, string>} id -> display name
 */
export function assignDisplayNames(pdfs = []) {
    const ordered = [...pdfs].sort((a, b) =>
        (new Date(a.createdAt || 0) - new Date(b.createdAt || 0)) || String(a._id).localeCompare(String(b._id)));
    const taken = new Set();
    const seen = new Map();
    const names = new Map();
    for (const p of ordered) {
        const name = String(p.originalName || 'document.pdf');
        const key = name.toLowerCase();
        let n = seen.get(key) || 0;
        let candidate = name;
        while (taken.has(candidate.toLowerCase())) {
            n += 1;
            const m = /^(.*?)(\.pdf)?$/i.exec(name);
            candidate = `${m[1]} (${n + 1})${m[2] || ''}`;
        }
        seen.set(key, n);
        taken.add(candidate.toLowerCase());
        names.set(String(p._id), candidate);
    }
    return names;
}

/** Copies of the given PDF records with a `displayName` field. */
export function withDisplayNames(pdfs = []) {
    const names = assignDisplayNames(pdfs);
    return pdfs.map((p) => ({ ...p, displayName: names.get(String(p._id)) }));
}
