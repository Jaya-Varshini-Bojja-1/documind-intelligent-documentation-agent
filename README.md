# DocuMind – Intelligent Technical Documentation Agent

DocuMind is a production-minded, evidence-grounded RAG application. Users will upload technical documentation and ask questions that are answered from retrieved source passages, with claim-level citations and verification.

**Current status: Milestone 0 — project foundation.** This milestone boots PostgreSQL with pgvector, a FastAPI health/readiness API, and a React placeholder. Document upload, parsing, embeddings, retrieval, the LangGraph agent, chat, citations, and evaluation are not implemented yet.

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
└── frontend/                   # React, TypeScript, Vite, Tailwind CSS
```

Later milestones will add ingestion, retrieval, agent, and evaluation code. Those packages are created when their milestone starts.

## Setup

From the repository root:

```bash
cp .env.example .env
docker compose up -d
```

`.env` is gitignored. M0 starts without an OpenAI API key.

Start the API:

```bash
cd backend
uv sync --group dev
uv run uvicorn app.main:app --reload --port 8000
```

Start the frontend in a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Then open [http://localhost:5173](http://localhost:5173). The Vite dev server proxies `/api` to `http://127.0.0.1:8000`.

## Health checks

- `GET /api/health` — process liveness. Returns 200 when the API is up. Does not touch the database.
- `GET /api/ready` — readiness. Returns 200 when PostgreSQL is reachable and the `vector` extension is installed; otherwise 503.

```bash
curl -sS http://127.0.0.1:8000/api/health
curl -sS http://127.0.0.1:8000/api/ready
```

## Tests and lint

Ordinary backend tests, including the skippable Compose integration test:

```bash
cd backend
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

The integration readiness test skips if Compose Postgres is unavailable. That keeps everyday `pytest` usable without Docker.

Frontend:

```bash
cd frontend
npm run build
npm run lint
```

## M0 acceptance gate

Run this gate with Compose Postgres already up:

```bash
docker compose up -d
docker compose ps
docker compose exec postgres psql -U documind -d documind -c "SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';"

cd backend
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run pytest -m integration

# with the API running on port 8000:
curl -sS http://127.0.0.1:8000/api/health
curl -sS http://127.0.0.1:8000/api/ready

cd ../frontend
npm run build
```

The M0 gate requires `/api/ready` and the integration readiness check to succeed against PostgreSQL with pgvector.

If the `vector` extension is missing after a Compose change, reset the local volume with `docker compose down -v` and start Compose again. `infra/postgres/init.sql` runs only on an empty volume.

## Architecture notes for later milestones

These decisions are approved for later work and are not implemented in M0:

- PostgreSQL with pgvector is the only database and vector store.
- Hybrid retrieval will combine PostgreSQL full-text search, pgvector cosine search, Reciprocal Rank Fusion, FastEmbed reranking, and neighboring-chunk expansion.
- The agent will be one LangGraph `StateGraph` workflow: Analyze → Retrieve → Grade Evidence → Retrieval Decision → Generate → Verify → Finalize.
- The MVP uses one default collection, with `collection_id` on every retrievable record.
- Original uploads will be stored on disk under `uploads/`. Metadata and extracted text will be stored in PostgreSQL.
- The Ask API will start as JSON. Server-sent events can be considered when live agent-trace updates are implemented.
- Evaluation will use 20 development questions and 25 held-out test questions. The fixture corpus and questions need review before they become the evaluation dataset.

Chunking parameters, PDF/OpenAPI parser choices, upload limits, the FastEmbed model, and LLM model IDs remain deferred until the milestone that needs them.

## Out of scope

OCR, web crawling, GraphRAG, model fine-tuning, multi-agent architecture, Kubernetes, and multi-tenant account management are outside this project.
