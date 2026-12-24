# DocuMind – Intelligent Technical Documentation Agent

DocuMind is a production-minded, evidence-grounded RAG application. Users will upload technical documentation and ask questions that are answered from retrieved source passages, with claim-level citations and verification.

**Current status: Milestone 3 — hybrid retrieval.** This milestone adds collection-scoped PostgreSQL full-text search, exact pgvector cosine retrieval, Reciprocal Rank Fusion, and evidence chunks with citation metadata. The LangGraph agent, chat, answer generation, reranking, and evaluation are not implemented yet.

## Prerequisites

These tools are expected to already be installed:

- Python 3.12
- uv
- Docker and Docker Compose
- Node.js and npm
- Git

PostgreSQL with pgvector runs through Docker Compose. A native PostgreSQL install is not required.

## Repository layout

```text
.
├── .env.example
├── docker-compose.yml          # PostgreSQL 17 + pgvector
├── infra/postgres/init.sql     # CREATE EXTENSION vector
├── backend/                    # FastAPI app, uv, Pytest, Ruff
│   ├── sql/                    # Numbered SQL migrations
│   ├── app/ingest/             # Validation, extraction, chunking, embeddings
│   ├── app/retrieval/          # FTS, cosine search, RRF, evidence assembly
│   ├── app/storage.py          # Original uploaded files
│   └── app/migrate.py          # Explicit migration runner
└── frontend/                   # React, JavaScript, Vite, Tailwind CSS
```

Later milestones will add agent and evaluation code. Those packages are created when their milestone starts.

## Setup

From the repository root:

```bash
cp .env.example .env
docker compose up -d
```

`.env` is gitignored. The API can boot without an OpenAI key. Document upload and retrieval require `OPENAI_API_KEY` and `EMBEDDING_MODEL`.

Apply the database schema. The API does not migrate on boot, and startup recovery expects migrations `001`, `002`, and `003`:

```bash
cd backend
uv sync --group dev
uv run python -m app.migrate
```

Start the API:

```bash
uv run uvicorn app.main:app --reload --port 8000
```

Start the frontend in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Then open [http://localhost:5173](http://localhost:5173). The Vite dev server proxies `/api` to `http://127.0.0.1:8000`. The frontend is still a placeholder; document upload is available through the HTTP API.

## Architecture

M3 keeps the approved persistence model:

- PostgreSQL 17 with pgvector is the only database and vector store.
- Access is synchronous through psycopg3. There is no ORM and no Alembic.
- Schema changes are numbered SQL files applied by `python -m app.migrate`.
- Original uploads are stored on disk under `UPLOAD_DIR` using `{collection_id}/{document_id}/{original_filename}`.
- Collection, document, extracted text, chunk, and embedding metadata live in PostgreSQL.
- Every document and chunk is scoped by `collection_id`. The MVP uses one default collection.
- Embeddings use OpenAI `text-embedding-3-small` with 1536 dimensions.
- Ingestion is synchronous: upload, validate, store, extract, chunk, embed, and persist in one request.
- Chunking uses `cl100k_base` with a 500-token target, 80-token overlap, and an 800-token maximum.

On startup the API opens the database pool and fails every leftover `pending` document from a previous process. Runtime recovery runs at the start of each upload and fails inactive `pending` documents whose heartbeat has been silent for `PENDING_HEARTBEAT_TIMEOUT_SECONDS`. Active ingestions in the current process are never failed by runtime recovery. Original files are retained when ingestion is interrupted or fails.

Document deletion removes the collection-scoped database record first, then the stored original. A database failure leaves both the record and the file in place. A missing original file is treated as already deleted. If the file delete fails after the database delete, the live document is already gone and an orphan file may remain.

Hybrid retrieval is a library service, `retrieve_evidence()`, and is not exposed as an HTTP route in this milestone. It searches only `ready` documents in the requested collection:

- Full-text search uses the `simple` configuration, `plainto_tsquery`, and the generated `chunks.search_vector` column.
- Vector search uses exact cosine distance over existing `vector(1536)` embeddings. There is no HNSW or IVFFlat index.
- Reciprocal Rank Fusion combines the two candidate lists with `k=60`, deduplicates by chunk ID, and breaks remaining ties by chunk ID.
- Each hit includes chunk text plus filename, heading path, page number, section kind, and OpenAPI citation fields.

## Supported formats

| Extension | Content | Notes |
| --- | --- | --- |
| `.md` | Markdown | Headings and fenced code are preserved for chunking. |
| `.txt` | Plain text | UTF-8 only. |
| `.pdf` | PDF | Text layer only. Encrypted PDFs are rejected. |
| `.yaml`, `.yml` | OpenAPI | OpenAPI 2.0 or 3.0/3.1. YAML loading is bounded and safe. |
| `.json` | OpenAPI | OpenAPI 2.0 or 3.0/3.1. JSON loading is bounded. |

YAML and JSON uploads must be OpenAPI documents. Local `$ref` values are resolved. Remote `$ref` fetching, OCR, URL ingestion, and web crawling are not supported.

## Configuration

Copy `.env.example` to `.env`. Important M3 settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | required | PostgreSQL URL. SQLite is rejected. |
| `UPLOAD_DIR` | `uploads` | Original-file root. Relative paths resolve from the repository root. |
| `MAX_UPLOAD_BYTES` | `10485760` | Maximum upload size. The API reads at most this many bytes plus one. |
| `MAX_PDF_PAGES` | `200` | PDF page limit. |
| `MAX_EXTRACTED_CHARACTERS` | `1000000` | Extracted-text character limit. |
| `YAML_MAX_ALIASES` | `50` | YAML alias bound. |
| `YAML_MAX_DEPTH` | `40` | YAML/JSON nesting bound. |
| `YAML_MAX_NODES` | `20000` | YAML/JSON node bound. |
| `YAML_MAX_EXPANDED_VISITS` | `50000` | YAML/JSON expansion bound. |
| `PENDING_HEARTBEAT_TIMEOUT_SECONDS` | `900` | Runtime recovery silence timeout. |
| `OPENAI_API_KEY` | empty | Required for upload and retrieval. |
| `EMBEDDING_MODEL` | empty | Set to `text-embedding-3-small` for ingestion and retrieval. |
| `EMBEDDING_TIMEOUT_SECONDS` | `30` | Embedding request timeout. |
| `EMBEDDING_MAX_RETRIES` | `3` | Retry count. `0` is allowed. |
| `EMBEDDING_BATCH_SIZE` | `64` | Embedding batch size. |
| `EMBEDDING_DIMENSIONS` | `1536` | Must match the `vector(1536)` schema. Retrieval rejects any other value. |
| `RETRIEVAL_FTS_CANDIDATE_LIMIT` | `40` | Full-text candidates considered before fusion. |
| `RETRIEVAL_VECTOR_CANDIDATE_LIMIT` | `40` | Cosine candidates considered before fusion. |
| `RETRIEVAL_RESULT_LIMIT` | `8` | Maximum evidence chunks returned after fusion. |
| `RETRIEVAL_MAX_QUERY_CHARACTERS` | `2000` | Maximum query length after trimming. |

## HTTP API

Public responses omit storage paths, checksums, heartbeat timestamps, secrets, and internal exception details.

- `GET /api/health` — process liveness. Returns 200 when the API is up. Does not touch the database.
- `GET /api/ready` — readiness. Returns 200 when PostgreSQL is reachable, the `vector` extension is installed, and migrations `001`, `002`, and `003` are recorded; otherwise 503.
- `GET /api/collections/default` — default collection metadata.
- `POST /api/collections/{collection_id}/documents` — multipart upload in field `file`. Returns 201 with the ready document.
- `GET /api/collections/{collection_id}/documents` — document list without extracted text.
- `GET /api/collections/{collection_id}/documents/{document_id}` — document detail, including extracted text.
- `GET /api/collections/{collection_id}/documents/{document_id}/status` — ingestion status.
- `DELETE /api/collections/{collection_id}/documents/{document_id}` — delete the document and stored original. Returns 204.

Upload errors use safe status codes: 400 for invalid or unreadable documents, 409 for a pending or ready checksum duplicate in the same collection, 413 for oversized uploads, 415 for unsupported formats, 502 for embedding provider failures, and 503 when embeddings are not configured. Failed ingestions keep a `failed` document record and the original file.

```bash
curl -sS http://127.0.0.1:8000/api/health
curl -sS http://127.0.0.1:8000/api/ready
curl -sS http://127.0.0.1:8000/api/collections/default
```

Retrieval is called from Python, not from an HTTP route:

```python
from uuid import UUID
from app.retrieval import retrieve_evidence

evidence = retrieve_evidence(UUID("..."), "How do refresh tokens expire?")
```

Empty queries, punctuation-only queries, missing collections, and embedding failures raise typed errors. A collection with no matching ready chunks returns an empty list.

## Tests and lint

Ordinary backend tests, including skippable Compose integration tests:

```bash
cd backend
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Integration tests skip if Compose Postgres is unavailable. That keeps everyday `pytest` usable without Docker. After Compose is up, apply migrations before expecting `/api/ready` or integration tests to succeed.

Frontend:

```bash
cd frontend
npm run build
npm run lint
```

## M3 acceptance gate

Run this gate with Compose Postgres already up:

```bash
docker compose up -d
docker compose ps
docker compose exec postgres psql -U documind -d documind -c "SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';"

cd backend
uv sync --group dev
uv run python -m app.migrate
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run pytest -m integration
uv run pytest -m integration

# with the API running on port 8000:
curl -sS http://127.0.0.1:8000/api/health
curl -sS http://127.0.0.1:8000/api/ready
```

The M3 gate requires migrations `001`, `002`, and `003`, `/api/ready` with `schema: ok`, supported-format uploads through the HTTP API, collection-scoped hybrid retrieval through `retrieve_evidence()`, and two consecutive integration runs against the same PostgreSQL volume.

If the `vector` extension is missing after a Compose change, reset the local volume with `docker compose down -v` and start Compose again. `infra/postgres/init.sql` runs only on an empty volume. Application tables are created by `uv run python -m app.migrate`, not by Compose init.

## Limitations

- Retrieval is library-only. There is no search, Ask, or chat HTTP API yet.
- FastEmbed reranking, neighboring-chunk expansion, HNSW indexes, chat, answer generation, and the LangGraph agent are not implemented.
- Full-text search indexes chunk content with the `simple` configuration. Identifier-token infrastructure is not included.
- Ingestion is synchronous and uses an in-process active-document registry, so this milestone assumes a single API process.
- PDF ingestion extracts the existing text layer only.
- OpenAPI ingestion resolves local references only.
- Duplicate detection applies to `pending` and `ready` documents with the same checksum in the same collection.
- A filesystem delete failure after a successful database delete can leave an orphan original file.

## Architecture notes for later milestones

These decisions are approved for later work and are not implemented in M3:

- Later retrieval work will add FastEmbed reranking and neighboring-chunk expansion on top of the M3 hybrid candidate list.
- The agent will be one LangGraph `StateGraph` workflow: Analyze → Retrieve → Grade Evidence → Retrieval Decision → Generate → Verify → Finalize.
- The Ask API will start as JSON. Server-sent events can be considered when live agent-trace updates are implemented.
- Evaluation will use 20 development questions and 25 held-out test questions. The fixture corpus and questions need review before they become the evaluation dataset.

The FastEmbed model and LLM model IDs remain deferred until the milestone that needs them.

## Out of scope

OCR, web crawling, GraphRAG, model fine-tuning, multi-agent architecture, Kubernetes, and multi-tenant account management are outside this project.
