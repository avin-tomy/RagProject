# Node PDF RAG

A full-stack RAG (Retrieval-Augmented Generation) web application that lets users upload PDFs (bank circulars, SOPs, manuals), index them into Pinecone, and ask questions with cited answers. Includes agentic multi-step retrieval, knowledge graph (Neo4j), multi-document filtering, and a React frontend.

```
PDF -> pdfLoader -> content-aware chunks -> OpenRouter embeddings -> Pinecone
                                                                          |
question -> embedding -> Pinecone top-K (filtered by doc) -> score filter -> LLM -> cited answer
                                                                          |
                                                                    Neo4j graph (entities/relations)
```

## Requirements

- Node.js 20 or newer
- An [OpenRouter API key](https://openrouter.ai/keys) (all chat, embedding and extraction models are called through OpenRouter)
- A [Pinecone API key](https://app.pinecone.io)
- A [MongoDB Atlas](https://www.mongodb.com/atlas) connection string
- A [Neo4j Aura](https://neo4j.com/cloud/aura/) instance (knowledge graph for relationship questions)

## Setup

```bash
npm install
cd frontend && npm install && cd ..
cp .env.example .env
# edit .env and fill in your keys
```

### Environment variables

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `PINECONE_API_KEY` | yes | – | Pinecone API key |
| `PINECONE_INDEX_NAME` | no | `rag-shared` | The one Pinecone index shared by all users (each user has their own namespace) |
| `MONGODB_URI` | yes | – | MongoDB Atlas connection string |
| `JWT_SECRET` | yes | – | JWT signing secret (≥32 chars) |
| `OPENROUTER_API_KEY` | yes | – | OpenRouter API key |
| `OPENROUTER_CHAT_MODEL` | no | `inclusionai/ling-3.0-flash` | Chat/agent model (any OpenRouter model with tool calling) |
| `OPENROUTER_EMBEDDING_MODEL` | no | `perplexity/pplx-embed-v1-0.6b` | Embedding model on OpenRouter |
| `EMBEDDING_DIMENSION` | no | 1024 | Must match the embedding model and the Pinecone index. Changing the embedding model requires re-indexing |
| `EXTRACTION_MODEL` | no | chat model | Model for entity extraction |
| `NEO4J_URI` | yes | – | Neo4j (Aura) connection URI: the knowledge graph for relationship questions |
| `NEO4J_USERNAME` | yes | – | Neo4j username |
| `NEO4J_PASSWORD` | yes | – | Neo4j password |
| `AGENTIC_RAG` | no | `true` | Multi-step agentic retrieval; set `false` for single-shot retrieval |
| `SCORE_THRESHOLD` | no | 0.1 | Min cosine similarity for a chunk |
| `TOP_K` | no | 6 | Default chunks retrieved per search |
| `MAX_PDFS_PER_USER` | no | 50 | PDFs a user may keep |
| `MAX_PENDING_PER_USER` | no | 10 | PDFs a user may have queued/indexing at once |
| `INDEX_CONCURRENCY` | no | 2 | Indexing jobs running at once on the server |
| `INDEX_CONCURRENCY_PER_USER` | no | 1 | Indexing jobs running at once per user |
| `GRAPH_CONCURRENCY` | no | 8 | Entity-extraction LLM calls in flight across all graph builds |
| `GRAPH_MAX_NODES` / `GRAPH_MAX_RELATIONSHIPS` | no | 180000 / 360000 | Stop building new graphs before Neo4j is full |
| `CHUNK_CACHE_MAX_USERS` / `CHUNK_CACHE_MAX_MB` / `CHUNK_CACHE_TTL_MINUTES` | no | 50 / 200 / 15 | In-memory chunk + keyword-index cache |
| `FAILED_UPLOAD_RETENTION_DAYS` | no | 7 | How long failed uploads keep their file for "Retry" |
| `PINECONE_CLOUD` | no | `aws` | Serverless cloud for new index |
| `PINECONE_REGION` | no | `us-east-1` | Serverless region for new index |
| `CORS_ORIGINS` | no | (all) | Comma-separated allowed origins |

Blank values are treated as unset. `SCORE_THRESHOLD` must be a number between `-1` and `1`.

## Running locally

```bash
# Terminal 1 — backend
npm run server

# Terminal 2 — frontend
cd frontend && npm run dev
```

Open http://localhost:5173 → sign up → upload a PDF → ask questions.

## Running tests

```bash
npm test            # syntax checks + behavioral tests (no API keys needed)
npm run test:syntax # syntax checks only
```

## How indexing works

- `pdfLoader.js` extracts text page by page using PDF.js (bundled with `pdf-parse`), with layout analysis: table rows are rebuilt and columns separated by ` | `, wide gaps and paragraph breaks are detected, and multi-column pages keep their column order.
- `chunking.js` removes running headers/footers (lines repeated on most pages), skips TOC pages, builds cross-page chunks.
- Each chunk is embedded with its document name as context (`Document: <name>`) and **before** the index is modified (safe against failures).
- Chunk text is also stored in MongoDB (`chunks` collection, one document per chunk) for reading-order page fetches and keyword search.
- Scanned (image-only) PDFs are rejected with a clear message; run OCR first.
- Embedding and upserting are separate phases (failed upserts don't re-embed).
- One shared Pinecone index (`PINECONE_INDEX_NAME`, default `rag-shared`) with a **namespace per user**; vector ids are `<documentId>-<chunk>`, so a document's vectors are listed and deleted by id prefix.
- Stale vectors for the same document are removed before re-indexing. The shared index is never deleted or recreated automatically.
- Index stats are polled to verify the expected vector count.
- Failed batches are retried with exponential backoff + jitter; `Retry-After` headers honored.
- If a graph is requested and Neo4j is configured, entities and relations are extracted via LLM and stored in Neo4j as a separate queued job after the PDF is searchable. Extraction calls are limited server-wide (`GRAPH_CONCURRENCY`); failed batches are reported as a warning ("Build Graph" retries). New graphs are refused when Neo4j nears `GRAPH_MAX_NODES` / `GRAPH_MAX_RELATIONSHIPS`.
- The original PDF is deleted from disk after successful indexing; failed uploads keep it for "Retry" (`FAILED_UPLOAD_RETENTION_DAYS`).

## Relationship questions

The app is tuned for questions about how things are connected (ownership and control chains, who links X and Y, dependencies, indirect effects):

- **Knowledge graph per upload**: tick "Build knowledge graph" when uploading (unticked by default), or click "Build Graph" on an indexed PDF later. Relationship tools need a graph for the PDF; without one the agent falls back to searching each pair of entities. The PDF is searchable immediately; the graph is built in the background.
- **Alias resolution**: abbreviations defined in the document ("Repco Home Finance Limited (RHFL)"), aliases reported by the extraction model, and acronym matching merge "RHFL" and "Repco Home Finance Limited" into one node, so chains do not break. Names already in the graph from other documents are reused, which links documents together.
- **Provenance on every relation**: evidence quotes, source chunks and page numbers, so each hop of an answer can be cited.
- **Entity linking** from the question via a Neo4j full-text index over names and aliases (exact, alias and fuzzy matches).
- **Agent playbook** for relationship questions: explore all entities at once, confirm each hop in its source passage, search for missing links, and answer hop by hop, separating stated links from inferred ones.

- **Graph status everywhere**: each PDF shows "Knowledge graph ready", queued (with position), being built, or a warning; the agent is told which documents have a graph and uses search for the others.
- **Resilient to Neo4j outages**: the server connects lazily and reconnects automatically; graph builds wait and retry (1, 2, 5, 10, then every 15 minutes for about 12 hours) instead of being skipped; a keep-alive query every 6 hours keeps the connection healthy and counts as activity for idle-pausing hosted instances. The checkbox is disabled when Neo4j is not configured, and the UI says when it is unreachable.
- **Cross-document chains**: the same entity in several PDFs is one graph node, so a chain can run through several documents, with each hop cited to its document and page.

Rebuild graphs of PDFs indexed before this version ("Build Graph") to get aliases and page citations on relations.

## Multiple PDFs and users

- Select or drop up to 10 PDFs at once; each is uploaded separately and shown with its own progress.
- Uploads go through an in-process **job queue**: at most `INDEX_CONCURRENCY` jobs on the server and `INDEX_CONCURRENCY_PER_USER` per user, first-in first-out, so one user's batch cannot starve others or trigger rate limits. Queued PDFs show their queue position.
- Limits per user: `MAX_PDFS_PER_USER` total, `MAX_PENDING_PER_USER` waiting at once (HTTP 429 with a clear message).
- On restart, queued/interrupted uploads and graph builds are re-queued from MongoDB (if the uploaded file is still on disk; on hosts with ephemeral disks a redeploy loses unfinished uploads, which are marked failed).
- Duplicate file names get distinct display names (`report (2).pdf`), so every document can be targeted by name.
- Each user's chunk text and keyword index are cached in memory between questions (LRU, `CHUNK_CACHE_*`), instead of reloading everything from MongoDB per question.

### Migrating from per-user Pinecone indexes

Older versions created one Pinecone index per user. Copy them into the shared index (vectors and metadata are copied as-is; nothing is re-embedded):

```bash
npm run migrate:pinecone -- --dry-run     # show what would be copied
npm run migrate:pinecone                  # copy and verify
npm run migrate:pinecone -- --delete-old  # copy, verify, then delete the legacy indexes
```

Chunk arrays stored inside old `Pdf` documents are moved to the `chunks` collection automatically when the server starts.

## How querying works

- The backend checks that the shared Pinecone index exists and is compatible (cached for a few minutes) and queries only the user's namespace.
- **Agentic mode** (default): the LLM decomposes the question, runs several hybrid searches (dense vectors + BM25 keyword search fused with reciprocal rank fusion), and can read whole pages, extract tables, calculate, and query the knowledge graph. Tool errors are reported back to the model instead of failing the request.
- **Classic mode** (`AGENTIC_RAG=false`): rewrite follow-up → embed query → Pinecone top-K → score filter → generate answer.
- **Document filtering**: select specific PDFs in the UI to restrict search; the agent only sees the selected documents. In classic mode, naming exactly one document in a non-comparative question narrows the search to it.
- **Simple page questions** ("summarize page 5") with a single document in scope pre-fetch that page in reading order; multi-part questions go through full retrieval.
- Retrieved chunks below `SCORE_THRESHOLD` are discarded; if no evidence is found, a fallback answer is returned. The model is told to say which parts the documents do not cover rather than guess.
- The model sees the last 10 conversation messages; the UI keeps the full conversation.
- Greetings/compliments are answered by the LLM directly (no DB search).

## LLM tools (agentic mode)

| Tool | Purpose |
|---|---|
| `search_documents` | Hybrid search (Pinecone vectors + BM25 keywords) with optional document filter |
| `get_page_content` | Full text of a page, in reading order, labelled by page and document |
| `extract_tables` | Table rows from a page (columns separated by ` \| `) |
| `calculate` | Safe math evaluation (`^`/`**` powers, `12%` percentages, thousands separators) |
| `explore_relationship` | One call for relationship questions: links every entity in the question to the graph (names, aliases, abbreviations, fuzzy), returns multi-hop connecting chains with relation labels, evidence and page citations, each entity's direct relations, and the source passages. Falls back to connections through shared passages when no explicit relation chain exists |
| `query_graph` | Fixed, read-only graph operations: `neighbors`, `path`, `list_entities`, `entity_types`, `relation_types` (no model-written Cypher; always scoped to the user and selected documents) |
| `get_related_entities` | Relations around an entity plus the passages that mention it |
| `list_documents` | List the documents in scope |
| `compare_documents` | Find shared entities across documents |

## Frontend (React)

```bash
cd frontend
npm install
npm run dev      # http://localhost:5173
npm run build    # production build
```

Features: login/signup, multi-file PDF upload (drag-and-drop, up to 10 at a time, 25 MB each), queue position, retry for failed uploads, per-PDF indexing progress (Vector DB + Graph DB bars), document filter pills, chat with markdown rendering + citations, "Build Graph" on-demand, remove (cleans vectors, chunks and graph), clear chat.

## Deployment (Railway)

```bash
npm run build    # builds frontend
npm start        # starts backend (serves frontend + API)
```

Set all env vars in Railway dashboard (set `PINECONE_INDEX_NAME` explicitly so every deploy uses the same shared index). The `railway.json` handles build/deploy. The backend serves the frontend from `frontend/dist`.

## Project structure

```
src/                     Backend (Node.js, Express, ES modules)
  server.js              Startup: config checks, databases, job queue, routes, static frontend
  config.js              Environment, models (OpenRouter), limits, Pinecone settings
  routes/                HTTP API
    auth.js              /api/auth: sign up, log in, current user
    pdfs.js              /api/pdfs: upload, list, retry, build graph, delete
    query.js             /api/query: answer a question
  ingestion/             PDF to chunks to vectors
    pdfLoader.js         Page text extraction with layout analysis (tables, columns, paragraphs)
    chunking.js          Header/footer removal, cross-page chunking
    indexing.js          Embedding and upserting into Pinecone (per-user namespace)
  retrieval/             Answering
    query.js             Chat session and agent loop (tools, citations, fallbacks)
    tools.js             Agent tools: hybrid search, pages, tables, calculator, graph tools
    chunkStore.js        Reading-order pages and BM25 keyword search
    chunkCache.js        Per-user LRU cache of chunk stores
    vectorIndex.js       Namespace helpers: list, fetch and delete a document's vectors
  graph/                 Knowledge graph (Neo4j)
    graph.js             Connection management, schema, read-only queries, entity linking
    graphBuilder.js      Graph construction: extraction, canonicalization, provenance
    graphAliases.js      Abbreviation and alias resolution
    entityExtractor.js   LLM extraction calls (server-wide concurrency limit)
  jobs/                  Background work
    jobQueue.js          Queue with global and per-user concurrency
    pdfJobs.js           Indexing and graph jobs, retries, restart recovery
  models/                Mongoose models: User, Pdf, Chunk
  middleware/            Auth middleware
  utils/                 Small helpers: retry, limiter, display names, document matching
scripts/                 Command-line tools
  index-pdf.js           npm run index -- <file.pdf> [--dry-run]
  reset.js               npm run reset -- [--yes]
  migratePinecone.js     npm run migrate:pinecone -- [--dry-run] [--delete-old]
  check-syntax.js        npm run test:syntax
tests/                   node:test behavioral tests (npm test)
frontend/                React (Vite) single-page app, see frontend/README.md
uploads/                 Uploaded PDFs awaiting indexing (git-ignored)
.env.example             Environment variable template
railway.json             Railway build and start commands
```
