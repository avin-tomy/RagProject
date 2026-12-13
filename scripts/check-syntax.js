// Syntax-check every JavaScript file in src/ and scripts/ (npm run test:syntax).
import { readdirSync, statSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..');
const files = [];
(function walk(dir) {
    for (const name of readdirSync(dir)) {
        const p = path.join(dir, name);
        if (statSync(p).isDirectory()) walk(p);
        else if (p.endsWith('.js')) files.push(p);
    }
})(path.join(root, 'src'));
for (const name of readdirSync(path.join(root, 'scripts'))) {
    if (name.endsWith('.js')) files.push(path.join(root, 'scripts', name));
}

let failed = 0;
for (const file of files) {
    const r = spawnSync(process.execPath, ['--check', file], { encoding: 'utf8' });
    if (r.status !== 0) {
        failed++;
        console.error(`✖ ${path.relative(root, file)}\n${r.stderr}`);
    }
}
console.log(`Syntax check: ${files.length - failed}/${files.length} files OK`);
process.exit(failed ? 1 : 0);
