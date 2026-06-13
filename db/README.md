# Database layer — PostgreSQL + Qdrant

This folder defines how **structured label data** (PostgreSQL) and **semantic search** (Qdrant) fit together for the openFDA prescription-label RAG app.

## Files

| File | Purpose |
|------|---------|
| [`sql_schema.sql`](./sql_schema.sql) | PostgreSQL tables, indexes, views — run against your Postgres instance |
| [`qdrant_schema.json`](./qdrant_schema.json) | Qdrant collection name, vector settings, payload fields, and filter patterns (reference for ingest/retrieval code) |

## High-level picture

```text
                    drug_products
                  (1 row per generic drug)
                  generic_name_norm PK
                           │
                           │  "metformin" has 74 manufacturers"
                           │
          ┌────────────────┴────────────────┐
          │                                 │
          ▼                                 ▼
    drug_labels                      (preflight only;
  (1 row per SPL label)              no section text)
    id PK  ◄──────────────────────────────────┐
    generic_name_norm FK (logical)            │
          │                                   │
          │ 1:N                               │
          ▼                                   │
    label_sections                            │
    (label_id, section_name) PK               │
    full section text                         │
          │                                   │
          │ chunk + embed (ingest)            │
          ▼                                   │
    Qdrant: drug_label_chunks                 │
    payload.label_id ─────────────────────────┘
    payload.section_name, manufacturer_name, …
```

- **PostgreSQL** = source of truth for metadata, full section text, exports, SQL filters, preflight.
- **Qdrant** = embeddings only; every point carries `label_id` to join back to Postgres.

There is **no foreign key** from Postgres to Qdrant (different systems). The contract is: **`drug_labels.id` = `payload.label_id`**.

---

## PostgreSQL tables

### 1. `drug_labels`

**One row = one openFDA label record** (one SPL document from one manufacturer, one version).

| Concept | Detail |
|---------|--------|
| Primary key | `id` (openFDA UUID string) |
| Grouping key | `generic_name_norm` — same drug name across many rows |
| `set_id` | SPL *set* (label revision family). **Not** shared across different manufacturers. |
| Typical row count | ~36,450 for full human Rx labels 2010–2026 |
| `ingestion_status` | `pending` → `sections_inserted` → `embedded` (or `failed`) — resume ingest with `WHERE ingestion_status = 'pending'` |

**Important:** Two manufacturers of “the same drug” → **two different `id`s** (and usually two different `set_id`s). Never use `set_id` to join manufacturers.

### 2. `label_sections`

**One row = one section’s full text** for one label.

| Column | Role |
|--------|------|
| `(label_id, section_name)` | Composite primary key |
| `content` | Cleaned plain text (HTML stripped at ingest) |
| `content_raw` | Optional original before cleaning |
| `is_embedded` | `true` after chunks exist in Qdrant |

Typical size: ~10–15 sections × 36k labels ≈ **400k–500k rows**.

### 3. `drug_products`

**One row = one normalized generic drug** — built during JSONL ingest for **mandatory preflight**.

| Column | Role |
|--------|------|
| `generic_name_norm` | Primary key; matches `drug_labels.generic_name_norm` |
| `manufacturer_count` | Distinct manufacturers for this drug |
| `manufacturers` | `TEXT[]` of manufacturer names |
| `label_count` | Total `drug_labels` rows (includes multiple versions per manufacturer) |

Typical size: ~3,600 rows.

**Preflight example:**

```sql
SELECT manufacturer_count, manufacturers, label_count
FROM drug_products
WHERE generic_name_norm = 'metformin hydrochloride';
```

If `manufacturer_count > 1` → multi-manufacturer comparison flow in the agent.

### Views

| View | Use |
|------|-----|
| `v_label_with_product` | Join label + preflight columns |
| `v_preflight` | Adds `preflight_mode`: `single_manufacturer` / `multi_manufacturer` |

---

## Relationships (PostgreSQL)

```text
drug_products (1) ──────< (N) drug_labels
     ON generic_name_norm = generic_name_norm
     (logical grouping; not a formal FK to keep ingest order simple)

drug_labels (1) ──────< (N) label_sections
     ON label_sections.label_id = drug_labels.id
     (FK with ON DELETE CASCADE)
```

We use a **logical** link `drug_products` ↔ `drug_labels` via `generic_name_norm` instead of a surrogate `product_id` to keep matching simple and aligned with how users ask questions (“metformin”).

---

## openFDA `id` vs `set_id`

| Field | Meaning | Use in this project |
|-------|---------|---------------------|
| `id` | Unique SPL document | **PK**, Qdrant join, citations |
| `set_id` | Revision family for one label lineage | DailyMed URL, optional “newer version” logic |

Example:

```text
Metformin — Teva:        id = aaa,  set_id = set-1
Metformin — Aurobindo:   id = bbb,  set_id = set-2   ← different id AND set_id
Metformin — Teva (2024): id = ccc,  set_id = set-1   ← same set_id as first Teva, new id
```

---

## Qdrant collection (`drug_label_chunks`)

Defined in [`qdrant_schema.json`](./qdrant_schema.json).

| Concept | Detail |
|---------|--------|
| Collection | `drug_label_chunks` |
| One point | One **chunk** of one **section** of one **label** |
| Point id | New UUID per chunk (not the openFDA `id`) |
| Join key | `payload.label_id` → `drug_labels.id` |

### Payload fields (denormalized for filters)

- `label_id`, `generic_name_norm`, `manufacturer_name`, `section_name`
- `chunk_index`, `chunk_count`
- `effective_time`, `has_boxed_warning`
- Optional `text_preview` (full text stays in Postgres)

### Why duplicate manufacturer/generic on each chunk?

Qdrant filters are fast on payload. SQL already stored the truth; copying a few keywords into Qdrant avoids a Postgres round-trip for every filter during vector search.

---

## Query flow examples

### A. “Side effects of metformin” (many manufacturers)

1. **Preflight** → `drug_products` → `manufacturer_count = 74`
2. **Postgres** → list `drug_labels.id` + `manufacturer_name` (optionally latest per manufacturer)
3. **Qdrant** → search with `generic_name_norm` + `section_name = adverse_reactions`, top-k per manufacturer (capped)
4. **Hydrate** → full text from `label_sections` if needed
5. **LLM** → comparison table + summary (not all 74 full labels in context)

### B. “Teva metformin side effects” (specific manufacturer)

1. **Postgres** → filter `generic_name_norm` + `manufacturer_name` → usually **one** `label_id`
2. **Qdrant** → filter `label_id` + `section_name`
3. **LLM** → single-label answer

### C. “List all drugs with QT prolongation warning” (huge set)

1. **Postgres** / vectors → many `label_id`s
2. If count > threshold → **export CSV/XLS** from SQL; LLM gets count + sample only
3. Vectors optional to **find** candidates; Postgres is authoritative for the export

---

## Apply PostgreSQL schema

```bash
# Example (adjust host/user/db)
psql -h localhost -U postgres -d openfda_rag -f db/sql_schema.sql
```

Or via Docker Compose once `docker-compose.yml` exists:

```bash
docker compose exec postgres psql -U postgres -d openfda_rag -f /docker-entrypoint-initdb.d/sql_schema.sql
```

---

## Embedding pipeline (label_chunks → embeddings → Qdrant)

```text
label_sections
       ↓  build_label_chunks.py
label_chunks
       ↓  embed_sync.py  →  openai_embedding_vectors.jsonl (289,502 × 1536)
       ↓  qdrant_ingest.py (TBD)  —  vectors + manifest → drug_label_chunks
Qdrant (point id = label_chunks.id)
```

Postgres holds metadata; Qdrant holds vectors + filter fields copied at upsert time.

## Ingest order (recommended)

1. Stream `data/raw/prescription_labels.jsonl`
2. Insert **`drug_labels`** + **`label_sections`** per line
3. Aggregate into **`drug_products`** (or run a post-pass `INSERT … SELECT`)
4. Build **`label_chunks`** from selected `label_sections`:
   ```bash
   python ingestion/vector_embeddings/chunking/build_label_chunks.py
   ```
   Chunking: 6000 / 400 / 200 chars (see `qdrant_schema.json` → `chunking_defaults`).
5. OpenAI embeddings (done if `openai_embedding_vectors.jsonl` has 289,502 lines):
   ```bash
   python ingestion/vector_embeddings/openai/embed_sync.py
   ```
6. Qdrant upsert:
   ```bash
   pip install qdrant-client
   python ingestion/qdrant_ingest.py
   ```
   Creates collection `drug_label_chunks`, payload indexes, upserts vectors + manifest.

---

## What we intentionally did not put in Postgres

- Embedding vectors (Qdrant only)
- Per-chunk rows in SQL (optional later if you need audit; start with Qdrant + `chunk_count` on `drug_labels`)

---

## Ingest from JSONL

```bash
pip install -r requirements.txt
cp .env.example .env   # edit Postgres credentials

python ingestion/postgres_ingest.py
python ingestion/postgres_ingest.py --rebuild-products-only   # refresh aggregates only
```

## Next code to write

- `ingestion/qdrant_ingest.py` — follow `qdrant_schema.json`
- `tools/preflight.py` — read `drug_products` / `v_preflight`
