import crypto from 'node:crypto';

/**
 * A user's tenant key: their Pinecone namespace in the shared index and the
 * `indexName` property that scopes all of their Neo4j nodes.
 */
export function generateTenantKey() {
    return `rag-${crypto.randomUUID().replace(/-/g, '').slice(0, 12)}`;
}
