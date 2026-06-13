# openFDA RAG

A hybrid retrieval-augmented generation (RAG) system over **~36,450 FDA human prescription drug labels** (2010–2026). Ask natural-language questions about side effects, warnings, interactions, contraindications, manufacturers, and more — grounded in official SPL label text with citations and optional comparison tables.

**Stack:** PostgreSQL (structured metadata + full section text) · Qdrant (~289k vector chunks) · FastAPI agent API · OpenAI / Gemini tool-calling LLMs

---

## Features

- **Agentic tool-calling loop** — the LLM chooses tools and iterates until it has enough evidence; no hardcoded query routing
- **Hybrid retrieval** — Qdrant dense search + Postgres full-text search, fused with reciprocal rank fusion (RRF), then LLM reranking
- **Multi-manufacturer comparisons** — parallel worker LLMs build section-by-section tables across manufacturers
- **Manufacturer-specific answers** — SQL lookup + full section text for one label
- **Cross-drug discovery** — semantic search across the corpus for clinical topics (e.g. cardiovascular boxed warnings)
- **Guarded read-only SQL** — `sql_query` tool for aggregate/metadata questions with safety rails
- **Exports & audit** — XLSX downloads for large result sets; full chat audit trail in Postgres

---

## Architecture

```mermaid
flowchart LR
    Client --> API["FastAPI /chat"]
    API --> Agent["Agent loop"]
    Agent --> Tools["Tools"]
    Tools --> PG[(PostgreSQL)]
    Tools --> QD[(Qdrant)]
    Tools --> LLM["OpenAI / Gemini"]
    PG --> Hydrate["Full section text"]
    QD --> Vectors["Dense search"]
    PG --> FTS["Keyword FTS"]
    Vectors --> Hybrid["RRF + rerank"]
    FTS --> Hybrid
    Hybrid --> Agent
```

| Layer | Role |
|-------|------|
| **PostgreSQL** | Labels, sections, chunks, `drug_products` preflight aggregates, audit logs |
| **Qdrant** | 1536-d embeddings (`text-embedding-3-small`) with filterable payload |
| **Agent** | Multi-turn tool loop (`AGENT_MAX_ITERATIONS`, default 8) |
| **API** | `POST /chat`, `GET /health`, `GET /downloads/{file}`, `GET /audit/logs` |

For schema details, entity relationships, and query-flow examples, see [`db/README.md`](db/README.md).

---

## Prerequisites

- **Python 3.10+**
- **PostgreSQL 14+** with the schema applied
- **Qdrant** (Docker is fine)
- **API keys** — OpenAI required for embeddings; OpenAI or Gemini for chat (configurable)

Large data files (`data/raw/`, `data/processed/`) are gitignored (~13 GB). You download and ingest them locally.

---

## Quick start (API only)

If Postgres and Qdrant are already loaded with the full corpus:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env   # fill in Postgres, Qdrant, API keys
```

Edit `environment.py` if you want to switch chat provider:

```python
PROVIDER = "openai"           # or "gemini" — chat / agent / workers
EMBEDDING_PROVIDER = "openai" # must stay "openai" unless you re-embed the corpus
```

Start the API:

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Chat:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the drug interactions for warfarin?"}'
```

Interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## Full setup (from scratch)

### 1. Start dependencies

**PostgreSQL** — create database and apply schema:

```bash
createdb openfda_rag
psql -h localhost -U postgres -d openfda_rag -f db/sql_schema.sql
psql -h localhost -U postgres -d openfda_rag -f db/migrations/001_add_label_chunks.sql
psql -h localhost -U postgres -d openfda_rag -f db/migrations/002_embedding_sections_and_sync.sql
psql -h localhost -U postgres -d openfda_rag -f db/migrations/003_agent_audit.sql
```

**Qdrant** (Docker example):

```bash
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 qdrant/qdrant
# Dashboard: http://localhost:6333/dashboard
```

### 2. Download openFDA labels

Streams human prescription labels (2010–2026) to `data/raw/prescription_labels.jsonl` (~3 GB):

```bash
python ingestion/download.py
```

### 3. Load PostgreSQL

```bash
python ingestion/postgres_ingest.py
# Refresh drug_products aggregates only:
python ingestion/postgres_ingest.py --rebuild-products-only
```

### 4. Chunk, embed, and index vectors

See [`ingestion/vector_embeddings/README.md`](ingestion/vector_embeddings/README.md) for details.

```bash
# Build label_chunks from section text
python ingestion/vector_embeddings/chunking/build_label_chunks.py

# Optional: refresh Qdrant payload manifest
python ingestion/vector_embeddings/openai/export_manifest.py

# Embed ~289k chunks (resumable; long-running)
python ingestion/vector_embeddings/openai/embed_sync.py

# Upsert into Qdrant
python ingestion/qdrant_ingest.py --limit 100   # smoke test
python ingestion/qdrant_ingest.py               # full corpus
```

### 5. Run the API

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

---

## Configuration

### `.env`

Copy from `.env.example`. Required variables:

| Variable | Purpose |
|----------|---------|
| `POSTGRES_*` | Database connection |
| `QDRANT_URL` | Qdrant HTTP endpoint (default `http://localhost:6333`) |
| `OPENAI_API_KEY` | Embeddings + chat (if `PROVIDER=openai`) |
| `GEMINI_API_KEY` | Chat (if `PROVIDER=gemini`) |

Useful tuning knobs (all optional):

| Variable | Default | Description |
|----------|---------|-------------|
| `AGENT_MAX_ITERATIONS` | `8` | Max agent tool-calling rounds |
| `SEMANTIC_SEARCH_LIMIT` | `10` | Results per semantic search |
| `SEMANTIC_SCORE_THRESHOLD` | `0.2` | Minimum relevance score |
| `HYBRID_SEARCH_ENABLED` | `true` | Dense + keyword fusion |
| `RERANK_ENABLED` | `true` | LLM rerank on candidate pool |
| `MAX_COMPARISON_MANUFACTURERS` | `5` | Cap for comparison tables |
| `SQL_QUERY_MAX_ROWS` | `100` | Row cap for `sql_query` tool |

### `environment.py`

- **`PROVIDER`** — LLM for agent, comparison workers, reranking (`openai` or `gemini`)
- **`EMBEDDING_PROVIDER`** — query vectors for Qdrant; **must match ingest**. The current index was built with OpenAI `text-embedding-3-small` (1536-d). Switching to Gemini requires re-running the full embed + Qdrant ingest pipeline.

---

## API

### `POST /chat`

```json
{
  "query": "Compare naproxen adverse reactions across manufacturers",
  "metadata": {}
}
```

**Response** includes:

- `answer` — grounded natural-language response
- `citations` — label IDs, manufacturers, sections, DailyMed links
- `table` — comparison or search preview (columns + rows)
- `export_url` — download link for large XLSX exports (`/downloads/...`)
- `preflight` — manufacturer count for the resolved drug
- `log_id` — audit log UUID

### `GET /health`

Returns LLM/embedding provider, models, and whether embedding config matches the Qdrant index.

### `GET /downloads/{filename}`

Serves generated XLSX files from `exports/` (comparison tables, search exports).

### `GET /audit/logs` · `GET /audit/logs/{id}`

Browse agent runs: tool calls, timings, errors, full response payload.

---

## Agent tools

| Tool | When the agent uses it |
|------|------------------------|
| `preflight_check` | First step for a named drug — how many manufacturers? |
| `semantic_search` | Section-scoped or cross-drug topic search (hybrid + rerank) |
| `search_drugs` | Metadata filters only (manufacturer, route, class, coarse flags) |
| `get_section_text` | Full verbatim section for a specific `label_id` |
| `create_comparison_table` | Multi-manufacturer section comparison with worker LLMs |
| `sql_query` | Read-only SQL for counts, lookups, manufacturer resolution |
| `export_xlsx` | Export arbitrary tabular results |

The agent is prompted to stay **in scope** (FDA drug labels only), decline off-topic questions, and pick the right tool pattern — e.g. `semantic_search` with `section_name=boxed_warning` for topic-specific boxed warnings, not `search_drugs(has_boxed_warning=true)`.

---

## Example queries

**Single drug, multi-manufacturer section**

> What are the side effects of naproxen?

**Manufacturer-specific**

> What are the adverse reactions for naproxen made by Redpharm Drug?

**Cross-drug clinical topic**

> Which drugs have a boxed warning for cardiovascular risk?

**Drug interactions**

> What are the drug interactions for warfarin?

**Cross-manufacturer comparison**

> Compare the warnings for ibuprofen across manufacturers

**Aggregate / SQL**

> How many drugs have a boxed warning?

---

## Project structure

```
openFDA-rag/
├── api/                 # FastAPI app, audit routes
├── agent/               # Orchestrator, prompts, tools, audit
├── services/            # DB, Qdrant, retrieval, LLM, embeddings, exports
├── ingestion/           # Download, Postgres ingest, chunking, embed, Qdrant upsert
├── db/                  # SQL schema, migrations, Qdrant schema reference
├── exports/             # Generated XLSX (gitignored)
├── data/                # Raw + processed data (gitignored)
├── environment.py       # Provider / model config
└── requirements.txt
```

---

## Data scale

| Artifact | Approx. size |
|----------|----------------|
| Raw JSONL | ~36,450 labels, ~3 GB |
| Postgres | ~400k section rows, ~3.6k drug products |
| Embeddings | ~289k chunks × 1536-d, ~8 GB vectors JSONL |
| Qdrant | ~289k points in `drug_label_chunks` |

---

## Local service commands

**PostgreSQL** (macOS example — adjust paths for your install):

```bash
/Library/PostgreSQL/18/bin/pg_ctl -D /Library/PostgreSQL/18/data start
/Library/PostgreSQL/18/bin/pg_ctl -D /Library/PostgreSQL/18/data stop
```

**Qdrant** (Docker):

```bash
docker start qdrant
docker stop qdrant
docker logs qdrant
```

**Python venv:**

```bash
source .venv/bin/activate
deactivate
```

---

## Security notes

- Never commit `.env` or API keys (see `.gitignore`)
- `sql_query` is read-only: `SELECT`/`WITH` only, statement timeout, row/cell caps, blocks writes and sensitive tables
- Download filenames are path-validated before serving from `exports/`

---

## License

Add your license here if publishing the repo.
