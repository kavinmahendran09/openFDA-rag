# Vector embedding pipeline

```
vector_embeddings/
├── chunking/          # Postgres → label_chunks
├── openai/            # OpenAI on-demand embeddings → vectors JSONL
└── README.md
```

## 1. Chunking

```bash
python ingestion/vector_embeddings/chunking/build_label_chunks.py
```

## 2. OpenAI embeddings (on-demand)

```bash
pip install -r requirements.txt   # openai, psycopg, python-dotenv

# Optional: refresh Qdrant payload manifest from Postgres
python ingestion/vector_embeddings/openai/export_manifest.py

# Embed (~289k chunks) — resumable, reads existing input JSONL by default
python ingestion/vector_embeddings/openai/embed_sync.py

# Or embed directly from Postgres (skips large JSONL file)
python ingestion/vector_embeddings/openai/embed_sync.py --source postgres
```

Set `OPENAI_API_KEY` in `.env`.

**Test run:** `embed_sync.py --limit 100 --no-mark-db`

**Resume after interrupt:** run `embed_sync.py` again (uses `openai_embed_checkpoint.json`).

**Start over:** `embed_sync.py --reset`

## Data files

| Path | Purpose |
|------|---------|
| `openai_embedding_batch_input.jsonl` | Optional text export (legacy); `embed_sync` reads this by default |
| `openai_embedding_manifest.jsonl` | Qdrant payload fields (`export_manifest.py`) |
| `openai_embedding_vectors.jsonl` | Output: `custom_id` + `embedding` |
| `openai_embed_checkpoint.json` | Resume state |

`label_chunks.id` = `custom_id` = Qdrant point id.

## 3. Qdrant ingest

```bash
pip install qdrant-client
python ingestion/qdrant_ingest.py --limit 100    # smoke test
python ingestion/qdrant_ingest.py              # full upsert (~289k points)
python ingestion/qdrant_ingest.py --verify-only
```

See `db/qdrant_schema.json`. Start Qdrant first (`docker start qdrant` → http://localhost:6333/dashboard).
