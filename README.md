# DocuMind – Intelligent Technical Documentation Agent

DocuMind is a production-minded, evidence-grounded RAG application. Users will upload technical documentation and ask questions that are answered from retrieved source passages, with claim-level citations and verification.

**Current status: Milestone 5 — evaluation framework.** This milestone adds a CLI evaluation harness that compares variants A–E on 20 development and 25 held-out questions. FastEmbed reranking, neighboring-chunk expansion, SSE, and frontend chat are not implemented yet.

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
│   ├── app/llm/                # Gemini structured-output client
│   ├── app/agent/              # LangGraph Ask workflow
│   ├── app/evaluation/         # M5 evaluation framework
│   ├── app/storage.py          # Original uploaded files
│   └── app/migrate.py          # Explicit migration runner
├── evaluation/                 # Synthetic corpus and 45-question dataset
└── frontend/                   # React, JavaScript, Vite, Tailwind CSS
```

## Setup

From the repository root:

```bash
cp .env.example .env
docker compose up -d
```

`.env` is gitignored. The API boots without any key. Document upload and retrieval need only `EMBEDDING_MODEL`. Ask also requires `GEMINI_API_KEY`, `LLM_FAST_MODEL`, `LLM_ANSWER_MODEL`, and `LLM_JUDGE_MODEL`.

Apply the database schema. The API does not migrate on boot, and startup recovery expects migrations `001` through `005`. Migration `005` changes the vector size, so documents ingested before it must be uploaded again:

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
- Embeddings run locally with `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions). The model reads at most 256 word pieces per chunk, so the rest of a longer chunk does not affect its vector.
- Ingestion is synchronous: upload, validate, store, extract, chunk, embed, and persist in one request.
- Chunking uses `cl100k_base` with a 500-token target, 80-token overlap, and an 800-token maximum.

On startup the API opens the database pool and fails every leftover `pending` document from a previous process. Runtime recovery runs at the start of each upload and fails inactive `pending` documents whose heartbeat has been silent for `PENDING_HEARTBEAT_TIMEOUT_SECONDS`. Active ingestions in the current process are never failed by runtime recovery. Original files are retained when ingestion is interrupted or fails.

Document deletion removes the collection-scoped database record first, then the stored original. A database failure leaves both the record and the file in place. A missing original file is treated as already deleted. If the file delete fails after the database delete, the live document is already gone and an orphan file may remain.

Hybrid retrieval is a library service, `retrieve_evidence()`, and is not exposed as its own HTTP route. Ask calls it internally. It searches only `ready` documents in the requested collection:

- Full-text search uses the `simple` configuration, `plainto_tsquery`, and the generated `chunks.search_vector` column.
- Vector search uses exact cosine distance over existing `vector(384)` embeddings. There is no HNSW or IVFFlat index.
- Reciprocal Rank Fusion combines the two candidate lists with `k=60`, deduplicates by chunk ID, and breaks remaining ties by chunk ID.
- Each hit includes chunk text plus filename, heading path, page number, section kind, and OpenAPI citation fields.

Ask uses one compiled LangGraph `StateGraph`: Analyze → Retrieve → Grade Evidence → Retrieval Decision → Generate → Verify → Finalize. The public answer is assembled only from verified claims. Citations must refer to evidence actually supplied to Generate. If the first retrieval returns no evidence, Grade skips the LLM and the workflow abstains without a second retrieval. One Grade-backed retrieval retry and one answer-repair attempt are allowed.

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

Copy `.env.example` to `.env`. Important settings:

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
| `GEMINI_API_KEY` | empty | Google AI Studio key. Required for Ask. |
| `EMBEDDING_MODEL` | empty | Set to `sentence-transformers/all-MiniLM-L6-v2`. |
| `EMBEDDING_BATCH_SIZE` | `64` | Embedding batch size. |
| `EMBEDDING_DIMENSIONS` | `384` | Must match the `vector(384)` schema. Retrieval rejects any other value. |
| `RETRIEVAL_FTS_CANDIDATE_LIMIT` | `40` | Full-text candidates considered before fusion. |
| `RETRIEVAL_VECTOR_CANDIDATE_LIMIT` | `40` | Cosine candidates considered before fusion. |
| `RETRIEVAL_RESULT_LIMIT` | `8` | Maximum evidence chunks returned after fusion. |
| `RETRIEVAL_MAX_QUERY_CHARACTERS` | `2000` | Maximum query length after trimming. |
| `LLM_FAST_MODEL` | empty | Analyze model ID, for example `gemini-3.5-flash-lite`. Required for Ask. |
| `LLM_ANSWER_MODEL` | empty | Generate/repair model ID. Required for Ask. |
| `LLM_JUDGE_MODEL` | empty | Grade and Verify model ID. Required for Ask. |
| `LLM_TIMEOUT_SECONDS` | `30` | Timeout applied to every LLM provider call. |
| `LLM_MAX_RETRIES` | `2` | Additional LLM retries after the first attempt. Retries are applied by the app: 2s then doubling up to 8s, or longer (up to 60s) when Gemini asks. |
| `ASK_MAX_QUESTION_CHARACTERS` | `2000` | Maximum Ask question length after trimming. |
| `AGENT_MAX_RETRIEVAL_ATTEMPTS` | `2` | Maximum retrieval attempts, including the first search. |
| `AGENT_MAX_REPAIR_ATTEMPTS` | `1` | Maximum answer-repair attempts. |
| `AGENT_GRAPH_RECURSION_LIMIT` | `16` | LangGraph recursion bound. |
| `AGENT_MAX_EVIDENCE_CHARACTERS` | `12000` | Whole-chunk prompt packing budget. |

## HTTP API

Public responses omit storage paths, checksums, heartbeat timestamps, secrets, and internal exception details.

- `GET /api/health` — process liveness. Returns 200 when the API is up. Does not touch the database.
- `GET /api/ready` — readiness. Returns 200 when PostgreSQL is reachable, the `vector` extension is installed, and migrations `001` through `005` are recorded; otherwise 503.
- `GET /api/collections/default` — default collection metadata.
- `POST /api/collections/{collection_id}/documents` — multipart upload in field `file`. Returns 201 with the ready document.
- `GET /api/collections/{collection_id}/documents` — document list without extracted text.
- `GET /api/collections/{collection_id}/documents/{document_id}` — document detail, including extracted text.
- `GET /api/collections/{collection_id}/documents/{document_id}/status` — ingestion status.
- `DELETE /api/collections/{collection_id}/documents/{document_id}` — delete the document and stored original. Returns 204.
- `POST /api/collections/{collection_id}/ask` — ask a collection-scoped documentation question. JSON body: `{"question":"..."}`. Returns `answered`, `partial`, `clarification_required`, or `abstained`.

Upload errors use safe status codes: 400 for invalid or unreadable documents, 409 for a pending or ready checksum duplicate in the same collection, 413 for oversized uploads, 415 for unsupported formats, 502 for embedding model failures, and 503 when embeddings are not configured. Failed ingestions keep a `failed` document record and the original file.

```bash
curl -sS http://127.0.0.1:8000/api/health
curl -sS http://127.0.0.1:8000/api/ready
curl -sS http://127.0.0.1:8000/api/collections/default
```

Ask example:

```bash
curl -sS http://127.0.0.1:8000/api/collections/<collection_id>/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"How do refresh tokens expire?"}'
```

Retrieval remains available from Python:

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
uv run mypy
uv run pytest
```

Integration tests skip if Compose Postgres is unavailable. That keeps everyday `pytest` usable without Docker. After Compose is up, apply migrations before expecting `/api/ready` or integration tests to succeed.

Frontend:

```bash
cd frontend
npm run build
npm run lint
```

## Evaluation

Evaluation is CLI-only. It uses a dedicated `evaluation` collection and does not change the production Ask API.

```bash
cd backend
uv run python -m app.evaluation validate-dataset
uv run python -m app.evaluation ingest-corpus
uv run python -m app.evaluation run --split dev --variants A,B,C,D,E
uv run python -m app.evaluation report --run-id <run_id> --format json
```

Default runs use the 20 development questions. Held-out scoring is a separate explicit command and must not be used for tuning:

```bash
uv run python -m app.evaluation run --split test --confirm-held-out --variants A,B,C,D,E
uv run python -m app.evaluation tune-check --split dev
```

`--judge-repeats` must be a positive integer. Each repeat is stored separately. When repeats are greater than 1, correctness and faithfulness use a majority vote; ties fail closed. Each question is bounded by `EVAL_QUESTION_TIMEOUT_SECONDS`. A timed-out question is recorded as `timeout` and later questions still run.

## M4 acceptance gate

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

The M4 gate requires migrations `001`, `002`, and `003`. M5 additionally requires migration `004`, `/api/ready` with `schema: ok`, supported-format uploads through the HTTP API, collection-scoped hybrid retrieval through `retrieve_evidence()`, Ask through `POST /api/collections/{collection_id}/ask`, and two consecutive integration runs against the same PostgreSQL volume.

If the `vector` extension is missing after a Compose change, reset the local volume with `docker compose down -v` and start Compose again. `infra/postgres/init.sql` runs only on an empty volume. Application tables are created by `uv run python -m app.migrate`, not by Compose init.

## Limitations

- Ask is a single-turn JSON API. There is no chat history, SSE, or frontend Ask UI yet.
- FastEmbed reranking, neighboring-chunk expansion, and HNSW indexes are not implemented.
- LLM model IDs are configurable and empty in `.env.example`; `gemini-3.5-flash-lite` was verified.
- If the first retrieval returns no evidence, Ask abstains and does not retry.
- Full-text search indexes chunk content with the `simple` configuration. Identifier-token infrastructure is not included.
- Ingestion is synchronous and uses an in-process active-document registry, so this milestone assumes a single API process.
- PDF ingestion extracts the existing text layer only.
- OpenAPI ingestion resolves local references only.
- Duplicate detection applies to `pending` and `ready` documents with the same checksum in the same collection.
- A filesystem delete failure after a successful database delete can leave an orphan original file.

## Architecture notes for later milestones

These decisions are approved for later work and are not implemented in M4:

- Later retrieval work will add FastEmbed reranking and neighboring-chunk expansion on top of the M3 hybrid candidate list.
- Server-sent events can be considered when live agent-trace updates are implemented.
- Evaluation uses 20 development questions and 25 held-out test questions. Held-out results must not be used for tuning.

The FastEmbed model remains deferred. LLM model IDs stay configurable and are not hardcoded.

## Out of scope

OCR, web crawling, GraphRAG, model fine-tuning, multi-agent architecture, Kubernetes, and multi-tenant account management are outside this project.
