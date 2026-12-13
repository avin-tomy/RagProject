import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

const require = createRequire(import.meta.url);

let pdfjsPromise;

// pdf-parse v1 bundles the same PDF.js build that @langchain/community's
// PDFLoader uses. Loading it directly keeps the dependency tree small.
async function loadPdfJs() {
    if (!pdfjsPromise) {
        const modulePath = require.resolve('pdf-parse/lib/pdf.js/v1.10.100/build/pdf.js');
        pdfjsPromise = import(pathToFileURL(modulePath).href).then((mod) => mod.default ?? mod);
    }
    return pdfjsPromise;
}

function median(values) {
    if (!values.length) return 0;
    const sorted = [...values].sort((a, b) => a - b);
    // Lower median: with two values, the smaller (typical) one.
    return sorted[Math.floor((sorted.length - 1) / 2)];
}

// A horizontal gap wider than this many font sizes separates table columns.
const COLUMN_GAP_EM = 1.5;
// An upward jump of more than this many font sizes in the content stream
// starts a new layout block (e.g. the next column of a two-column page).
const BLOCK_JUMP_EM = 8;

/**
 * Turn PDF.js text items into readable text.
 *
 * - Items whose baselines differ only slightly (superscripts, table cells that
 *   are vertically centred) stay on one line instead of being split.
 * - Within a block, items are re-ordered top-to-bottom / left-to-right, which
 *   rebuilds table rows that the PDF emits cell by cell.
 * - The content-stream order of blocks is kept, so multi-column pages are not
 *   interleaved line by line.
 * - Wide horizontal gaps become " | " (column separators); small gaps become a
 *   space; larger vertical gaps become paragraph breaks.
 *
 * @param {Array<{ str?: string, transform?: number[], width?: number, height?: number }>} items
 * @returns {string}
 */
export function layoutPageText(items) {
    const segs = [];
    for (const item of items || []) {
        if (!item || typeof item.str !== 'string' || !item.str.trim()) continue;
        const t = Array.isArray(item.transform) ? item.transform : [1, 0, 0, 1, 0, 0];
        const size = Math.hypot(t[2], t[3]) || Number(item.height) || 10;
        segs.push({ text: item.str, x: t[4], y: t[5], w: Number(item.width) || 0, size });
    }
    if (segs.length === 0) return '';

    const baseSize = median(segs.map((s) => s.size)) || 10;

    // Split the stream into blocks at large upward jumps.
    const blocks = [[segs[0]]];
    for (let i = 1; i < segs.length; i++) {
        if (segs[i].y - segs[i - 1].y > BLOCK_JUMP_EM * baseSize) blocks.push([]);
        blocks[blocks.length - 1].push(segs[i]);
    }

    const blockTexts = [];
    for (const block of blocks) {
        const sorted = [...block].sort((a, b) => b.y - a.y || a.x - b.x);
        const lines = [];
        for (const s of sorted) {
            const line = lines[lines.length - 1];
            const tol = 0.5 * Math.min(s.size, line?.size ?? s.size);
            if (line && Math.abs(line.y - s.y) <= tol) {
                line.segs.push(s);
            } else {
                lines.push({ y: s.y, size: s.size, segs: [s] });
            }
        }

        const lineTexts = lines.map((line) => {
            const parts = [...line.segs].sort((a, b) => a.x - b.x);
            let text = '';
            let prev = null;
            for (const s of parts) {
                if (prev) {
                    const gap = s.x - (prev.x + prev.w);
                    const em = Math.max(prev.size, s.size);
                    if (gap > COLUMN_GAP_EM * em) {
                        text = `${text.trimEnd()} | `;
                    } else if (gap > 0.15 * em && !/\s$/.test(text) && !/^\s/.test(s.text)) {
                        text += ' ';
                    }
                }
                text += prev && text.endsWith(' | ') ? s.text.trimStart() : s.text;
                prev = s;
            }
            return text.replace(/[ \t]+$/g, '');
        });

        // Paragraph breaks: vertical gaps clearly larger than the usual line spacing.
        const gaps = [];
        for (let i = 1; i < lines.length; i++) gaps.push(lines[i - 1].y - lines[i].y);
        const typicalGap = median(gaps.filter((g) => g > 0)) || baseSize * 1.2;

        let out = lineTexts[0] ?? '';
        for (let i = 1; i < lines.length; i++) {
            const gap = lines[i - 1].y - lines[i].y;
            const paragraph = gap > typicalGap * 1.4 && gap > lines[i].size * 1.2;
            out += (paragraph ? '\n\n' : '\n') + lineTexts[i];
        }
        blockTexts.push(out);
    }

    return blockTexts.join('\n\n');
}

/**
 * Extract text from a PDF, one entry per page.
 *
 * @param {string} filePath
 * @returns {Promise<{
 *   pages: { page: number, text: string }[],
 *   totalPages: number,
 *   version: string,
 *   info: object | undefined,
 * }>}
 */
export async function loadPdfPages(filePath) {
    let getDocument;
    let version;
    try {
        ({ getDocument, version } = await loadPdfJs());
    } catch (err) {
        throw new Error(`Could not load the PDF parser from pdf-parse: ${err.message}`);
    }

    const data = new Uint8Array(await readFile(filePath));
    const pdf = await getDocument({
        data,
        useWorkerFetch: false,
        isEvalSupported: false,
        useSystemFonts: true,
    }).promise;

    // The parsed document holds fonts and page data in memory until it is
    // destroyed; without this a long-running server grows with every upload.
    try {
        const meta = await pdf.getMetadata().catch(() => null);
        const pages = [];
        for (let pageNumber = 1; pageNumber <= pdf.numPages; pageNumber++) {
            const page = await pdf.getPage(pageNumber);
            try {
                const content = await page.getTextContent();
                const text = content.items.length ? layoutPageText(content.items) : '';
                if (text.trim()) pages.push({ page: pageNumber, text });
            } finally {
                page.cleanup();
            }
        }
        return { pages, totalPages: pdf.numPages, version, info: meta?.info };
    } finally {
        await pdf.destroy().catch(() => {});
    }
}
