import 'dotenv/config';
import mongoose from 'mongoose';
import { pathToFileURL } from 'node:url';
import { createPineconeClient, getSharedIndexName, isNotFoundError } from '../src/config.js';
import { ensurePineconeIndex } from '../src/ingestion/indexing.js';
import { sleep } from '../src/utils/retry.js';

const USAGE = `Usage: npm run migrate:pinecone -- [--dry-run] [--delete-old]

Copy every user's legacy per-user Pinecone index ("rag-xxxxxxxxxxxx") into
their namespace of the shared index (PINECONE_INDEX_NAME, default "rag-shared").
Vectors and metadata are copied as-is, so nothing is re-embedded. Safe to run
more than once.

Options:
  --dry-run     Only report what would be copied
  --delete-old  Delete each legacy index after its copy has been verified
  -h, --help    Show this help`;

const LEGACY_INDEX = /^rag-[0-9a-f]{12}$/;
const BATCH = 100;

export function parseMigrateArgs(argv) {
    const opts = { dryRun: false, deleteOld: false, help: false };
    for (const a of argv) {
        if (a === '--dry-run') opts.dryRun = true;
        else if (a === '--delete-old') opts.deleteOld = true;
        else if (a === '-h' || a === '--help') opts.help = true;
        else throw new Error(`Unknown option "${a}"\n\n${USAGE}`);
    }
    return opts;
}

async function listAllIds(index) {
    const ids = [];
    let paginationToken;
    do {
        const page = await index.listPaginated({ limit: BATCH, paginationToken });
        for (const v of page.vectors || []) if (v.id) ids.push(v.id);
        paginationToken = page.pagination?.next;
    } while (paginationToken);
    return ids;
}

async function namespaceCount(index, namespace) {
    const stats = await index.describeIndexStats();
    return stats.namespaces?.[namespace]?.recordCount ?? 0;
}

/**
 * @returns {Promise<Array<{ index: string, vectors: number, copied: number, verified: boolean, deleted: boolean }>>}
 */
export async function migrateToSharedIndex({ dryRun = false, deleteOld = false, pinecone = createPineconeClient(), knownNamespaces = null, log = console.log } = {}) {
    const sharedName = getSharedIndexName();
    const { indexes = [] } = await pinecone.listIndexes();
    const legacy = indexes
        .map((i) => i.name)
        .filter((n) => n !== sharedName && LEGACY_INDEX.test(n))
        .filter((n) => !knownNamespaces || knownNamespaces.has(n));

    log(`Shared index: "${sharedName}". Legacy per-user indexes found: ${legacy.length}`);
    if (legacy.length === 0) return [];

    if (!dryRun) await ensurePineconeIndex(pinecone, sharedName);
    const shared = pinecone.Index(sharedName);

    const results = [];
    for (const name of legacy) {
        const source = pinecone.Index(name);
        const ids = await listAllIds(source);
        const result = { index: name, vectors: ids.length, copied: 0, verified: false, deleted: false };
        log(`- ${name}: ${ids.length} vectors -> namespace "${name}"`);
        if (dryRun) {
            results.push(result);
            continue;
        }

        const target = shared.namespace(name);
        for (let i = 0; i < ids.length; i += BATCH) {
            const fetched = await source.fetch(ids.slice(i, i + BATCH));
            const records = Object.values(fetched.records || {})
                .filter((r) => Array.isArray(r.values) && r.values.length)
                .map((r) => ({ id: r.id, values: r.values, ...(r.metadata ? { metadata: r.metadata } : {}) }));
            if (records.length) await target.upsert(records);
            result.copied += records.length;
        }

        // Index stats are eventually consistent; wait for the copy to show up.
        for (let attempt = 0; attempt < 30; attempt++) {
            if (await namespaceCount(shared, name) >= ids.length) {
                result.verified = true;
                break;
            }
            await sleep(2000);
        }
        log(`  copied ${result.copied}/${ids.length}, verified: ${result.verified}`);

        if (deleteOld && result.verified) {
            try {
                await pinecone.deleteIndex(name);
                result.deleted = true;
                log(`  deleted legacy index ${name}`);
            } catch (err) {
                if (!isNotFoundError(err)) throw err;
            }
        }
        results.push(result);
    }
    return results;
}

if (import.meta.url === pathToFileURL(process.argv[1] || '').href) {
    const opts = parseMigrateArgs(process.argv.slice(2));
    if (opts.help) {
        console.log(USAGE);
        process.exit(0);
    }
    (async () => {
        // When MongoDB is configured, only migrate indexes that belong to a user.
        let knownNamespaces = null;
        if (process.env.MONGODB_URI) {
            await mongoose.connect(process.env.MONGODB_URI);
            const { User } = await import('../src/models/User.js');
            knownNamespaces = new Set((await User.find().select('pineconeIndexName').lean()).map((u) => u.pineconeIndexName));
        }
        const results = await migrateToSharedIndex({ ...opts, knownNamespaces });
        const failed = results.filter((r) => !opts.dryRun && !r.verified);
        if (failed.length) {
            console.error(`Copy not verified for: ${failed.map((r) => r.index).join(', ')}`);
            process.exitCode = 1;
        }
        if (mongoose.connection.readyState) await mongoose.disconnect();
    })().catch((err) => {
        console.error(err.message || err);
        process.exit(1);
    });
}
