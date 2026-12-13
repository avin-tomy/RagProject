import { User } from './User.js';
import { Pdf } from './Pdf.js';
import { logger } from '../utils/logger.js';

/**
 * Fill `tenantKey` from the fields it replaces (User.pineconeIndexName,
 * Pdf.indexName). The old fields are copied, not removed, so a deploy of the
 * previous version keeps working against the same database. Idempotent.
 */
export async function renameTenantKeyFields() {
    const users = await User.collection.updateMany(
        { pineconeIndexName: { $exists: true }, tenantKey: { $exists: false } },
        [{ $set: { tenantKey: '$pineconeIndexName' } }]
    );
    const pdfs = await Pdf.collection.updateMany(
        { indexName: { $exists: true }, tenantKey: { $exists: false } },
        [{ $set: { tenantKey: '$indexName' } }]
    );
    if (users.modifiedCount || pdfs.modifiedCount) {
        logger.info(`Set tenantKey on ${users.modifiedCount} user(s) and ${pdfs.modifiedCount} PDF(s).`);
    }
}
