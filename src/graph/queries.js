// Read-only Cypher used by the agent's graph tools.
//
// The model never writes Cypher. Every query here is fixed, parameterized,
// scoped to the user's tenant key ($indexName, bound by graph.queryGraph) and
// to the allowed documents ($docIds), and runs in a READ transaction with a
// timeout. Free-form Cypher could read other users' data (all users share
// one Neo4j database) and small models often generate invalid queries.

export const TRIPLE = `{from: startNode(r).name, relation: r.type, to: endNode(r).name, evidence: r.evidence, pages: r.pages, chunkIds: r.chunkIds, documentId: r.documentId, dates: r.dates, details: r.details}`;

export const REL_FILTER = `($docIds IS NULL OR r.documentId IN $docIds) AND ($relationType IS NULL OR r.type = $relationType)`;

export const GRAPH_OPERATIONS = {
    entity_types: `
        MATCH (c:Chunk {indexName:$indexName})-[:MENTIONS]->(e:Entity {indexName:$indexName})
        WHERE $docIds IS NULL OR c.documentId IN $docIds
        RETURN e.type AS type, count(DISTINCT e) AS entities
        ORDER BY entities DESC LIMIT $limit`,
    relation_types: `
        MATCH (:Entity {indexName:$indexName})-[r:RELATES_TO]->(:Entity {indexName:$indexName})
        WHERE $docIds IS NULL OR r.documentId IN $docIds
        RETURN r.type AS relation, count(*) AS count
        ORDER BY count DESC LIMIT $limit`,
    list_entities: `
        MATCH (e:Entity {indexName:$indexName})
        WHERE ($type IS NULL OR toLower(e.type) = toLower($type))
          AND ($entity IS NULL OR toLower(e.name) CONTAINS toLower($entity)
               OR any(a IN coalesce(e.aliases, []) WHERE toLower(a) CONTAINS toLower($entity)))
        OPTIONAL MATCH (c:Chunk {indexName:$indexName})-[:MENTIONS]->(e)
        WHERE $docIds IS NULL OR c.documentId IN $docIds
        WITH e, collect(DISTINCT c.page) AS pages
        WHERE $docIds IS NULL OR size(pages) > 0
        RETURN e.name AS name, e.type AS type, e.aliases AS aliases, e.description AS description, pages[0..10] AS pages
        ORDER BY size(pages) DESC, name LIMIT $limit`,
    neighbors: (hops) => `
        MATCH (a:Entity {indexName:$indexName}) WHERE a.name IN $names
        MATCH (a)-[rels:RELATES_TO*1..${hops}]-(b:Entity {indexName:$indexName})
        WHERE all(r IN rels WHERE ${REL_FILTER})
        RETURN DISTINCT [r IN rels | ${TRIPLE}] AS triples
        LIMIT $limit`,
    path: (hops) => `
        MATCH (a:Entity {indexName:$indexName}) WHERE a.name IN $names
        MATCH (b:Entity {indexName:$indexName}) WHERE b.name IN $targets AND a <> b
        MATCH p = allShortestPaths((a)-[:RELATES_TO*..${hops}]-(b))
        WHERE all(r IN relationships(p) WHERE $docIds IS NULL OR r.documentId IN $docIds)
        RETURN [r IN relationships(p) | ${TRIPLE}] AS triples, length(p) AS hops
        ORDER BY hops LIMIT $limit`,
    // Like "path", but every entity between the two ends is a person or an
    // organisation. Places, concepts and documents are hubs that make
    // unrelated people look connected ("both LOCATED_IN Norwich"), and a
    // 2-hop hub path would otherwise hide the real 3-hop family chain.
    peoplePath: (hops) => `
        MATCH (a:Entity {indexName:$indexName}) WHERE a.name IN $names
        MATCH (b:Entity {indexName:$indexName}) WHERE b.name IN $targets AND a <> b
        MATCH p = allShortestPaths((a)-[:RELATES_TO*..${hops}]-(b))
        WHERE all(r IN relationships(p) WHERE $docIds IS NULL OR r.documentId IN $docIds)
          AND all(n IN nodes(p)[1..-1] WHERE n.type IN ['Person', 'Organization'])
        RETURN [r IN relationships(p) | ${TRIPLE}] AS triples, length(p) AS hops
        ORDER BY hops LIMIT $limit`,
    // Fallback when no explicit relation chain exists: entities that appear in
    // the same passage are connected through that passage (Entity <-MENTIONS-
    // Chunk -MENTIONS-> Entity), possibly combined with explicit relations.
    coMentionPath: (maxRels) => `
        MATCH (a:Entity {indexName:$indexName}) WHERE a.name IN $names
        MATCH (b:Entity {indexName:$indexName}) WHERE b.name IN $targets AND a <> b
        MATCH p = shortestPath((a)-[:RELATES_TO|MENTIONS*..${maxRels}]-(b))
        WHERE all(n IN nodes(p) WHERE NOT n:Chunk OR $docIds IS NULL OR n.documentId IN $docIds)
          AND all(r IN relationships(p) WHERE type(r) = 'MENTIONS' OR $docIds IS NULL OR r.documentId IN $docIds)
        RETURN [n IN nodes(p) | CASE WHEN n:Chunk
                    THEN {chunk: n.id, page: n.page, pageEnd: n.pageEnd, documentId: n.documentId}
                    ELSE {entity: n.name} END] AS nodes,
               [r IN relationships(p) | {kind: type(r), relation: r.type, start: startNode(r).name, end: endNode(r).name,
                    evidence: r.evidence, pages: r.pages, chunkIds: r.chunkIds, documentId: r.documentId,
                    dates: r.dates, details: r.details}] AS rels,
               length(p) AS length
        ORDER BY length LIMIT $limit`,
};

/** Every relation of the given entities, strongest first. */
export const RELATED_RELATIONS = `
    MATCH (a:Entity {indexName:$indexName})-[r:RELATES_TO]-(b:Entity {indexName:$indexName})
    WHERE a.name IN $names AND ${REL_FILTER}
    RETURN DISTINCT ${TRIPLE} AS hop, coalesce(r.weight, 1) AS weight
    ORDER BY weight DESC
    LIMIT 50`;

/** Passages that mention the given entities, in reading order. */
export const ENTITY_PASSAGES = `
    MATCH (c:Chunk {indexName:$indexName})-[:MENTIONS]->(e:Entity {indexName:$indexName})
    WHERE e.name IN $names
      AND ($docIds IS NULL OR c.documentId IN $docIds)
    RETURN DISTINCT c.id AS id, c.documentId AS documentId, c.page AS page, c.pageEnd AS pageEnd, c.text AS text, c.index AS idx
    ORDER BY documentId, idx
    LIMIT 12`;

/** Parent and marriage edges, for computing kinship (graph/kinship.js). */
export const FAMILY_EDGES = `
    MATCH (a:Entity {indexName:$indexName})-[r:RELATES_TO]->(b:Entity {indexName:$indexName})
    WHERE r.type IN ['PARENT_OF', 'ADOPTED', 'BIOLOGICAL_PARENT_OF', 'STEP_PARENT_OF', 'SPOUSE_OF', 'SIBLING_OF']
      AND ($docIds IS NULL OR r.documentId IN $docIds)
    RETURN a.name AS from, b.name AS to, r.type AS type, r.details AS details
    LIMIT 20000`;
