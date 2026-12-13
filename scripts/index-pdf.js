// Command-line indexer: index one PDF into the Pinecone index named by
// PINECONE_INDEX_NAME (no namespace, no knowledge graph).
//
//   npm run index -- path/to/file.pdf [--dry-run]
import { indexing, parseIndexArgs, resolvePdfPath, INDEX_USAGE } from '../src/ingestion/indexing.js';

let args;
try {
    args = parseIndexArgs(process.argv.slice(2));
} catch (err) {
    console.error(err.message);
    process.exit(1);
}
if (args.help) {
    console.log(INDEX_USAGE);
    process.exit(0);
}
if (!args.pdfPath) {
    console.error(`A PDF path is required\n\n${INDEX_USAGE}`);
    process.exit(1);
}

indexing({ pdfPath: resolvePdfPath(args.pdfPath), dryRun: args.dryRun })
    .then(() => process.exit(process.exitCode || 0))
    .catch((err) => {
        console.error(err.message || err);
        process.exit(1);
    });
