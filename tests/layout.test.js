import test from 'node:test';
import assert from 'node:assert/strict';
import { layoutPageText } from '../src/ingestion/pdfLoader.js';
import { removeRepeatedLines } from '../src/ingestion/chunking.js';

// Build a PDF.js-like text item at (x, y) with a font size of 10.
const item = (str, x, y, width = str.length * 5) => ({ str, transform: [10, 0, 0, 10, x, y], width, height: 10 });

test('layoutPageText rebuilds table rows emitted cell by cell', () => {
    // Cells of two rows, emitted column by column with slightly different baselines.
    const items = [
        item('Instrument', 50, 700), item('Term loan', 50, 686),
        item('Amount', 200, 701), item('3,000.00', 200, 685),
        item('Rating', 320, 700), item('AA- (Stable)', 320, 686),
    ];
    assert.equal(layoutPageText(items), 'Instrument | Amount | Rating\nTerm loan | 3,000.00 | AA- (Stable)');
});

test('layoutPageText keeps two-column pages in column order', () => {
    const lines = 20;
    const left = Array.from({ length: lines }, (_, i) => item(`Left ${i}`, 50, 700 - i * 12));
    // The right column starts back at the top of the page: a large upward jump.
    const right = Array.from({ length: lines }, (_, i) => item(`Right ${i}`, 320, 700 - i * 12));
    const text = layoutPageText([...left, ...right]);
    const expected = [
        left.map((l) => l.str).join('\n'),
        right.map((r) => r.str).join('\n'),
    ].join('\n\n');
    assert.equal(text, expected);
});

test('layoutPageText inserts spaces between separate words and paragraph breaks', () => {
    const items = [
        item('record', 50, 700, 30), item('a', 83, 700, 5), item('branch', 91, 700, 30),
        item('next line', 50, 688), item('new paragraph', 50, 660),
    ];
    assert.equal(layoutPageText(items), 'record a branch\nnext line\n\nnew paragraph');
});

test('removeRepeatedLines strips running headers and page numbers only', () => {
    const topics = ['alpha', 'beta', 'gamma', 'delta'];
    const body = (t) => Array.from({ length: 12 }, (_, i) => `${t} sentence ${'x'.repeat(i + 1)}`).join('\n');
    const pages = topics.map((t, i) => ({
        page: i + 1,
        text: `www.example.in | Label : Public\nPage |${i + 1}\n${body(t)}\nFooter Corp`,
    }));
    const cleaned = removeRepeatedLines(pages);
    assert.equal(cleaned[0].text, body('alpha'));
    assert.equal(cleaned[3].text, body('delta'));
    // Too few pages to infer boilerplate: unchanged.
    assert.deepEqual(removeRepeatedLines(pages.slice(0, 2)), pages.slice(0, 2));
});
