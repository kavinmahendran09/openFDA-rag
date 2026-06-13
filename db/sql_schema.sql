-- openFDA-rag — PostgreSQL schema
-- One row per SPL label (openFDA record). Sections and product summaries are normalized.

CREATE EXTENSION IF NOT EXISTS "pg_trgm";
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ---------------------------------------------------------------------------
-- drug_labels
-- One row per openFDA label record (~36,450 for full 2010–2026 Rx corpus).
-- Primary key `id` is the openFDA SPL document id (links to Qdrant payload.label_id).
-- ---------------------------------------------------------------------------
CREATE TABLE drug_labels (
    id                  TEXT PRIMARY KEY,
    set_id              TEXT NOT NULL,

    effective_time      DATE,
    version             INTEGER,

    -- openfda[] fields (openFDA often returns arrays; we store as TEXT[])
    brand_name          TEXT[],
    generic_name        TEXT[],
    generic_name_norm   TEXT NOT NULL,
    substance_name      TEXT[],
    manufacturer_name   TEXT[],
    application_number  TEXT[],
    product_type        TEXT,
    route               TEXT[],
    pharm_class_epc     TEXT[],
    pharm_class_moa     TEXT[],
    pharm_class_cs      TEXT[],
    rxcui               TEXT[],
    unii                TEXT[],

    -- Derived at ingestion
    has_boxed_warning   BOOLEAN NOT NULL DEFAULT FALSE,
    sections_available  TEXT[] NOT NULL DEFAULT '{}',
    chunk_count         INTEGER NOT NULL DEFAULT 0,
    ingestion_status    TEXT NOT NULL DEFAULT 'pending'
        CHECK (ingestion_status IN (
            'pending',
            'sections_inserted',
            'embedded',
            'failed'
        )),

    -- External links
    api_url             TEXT,
    dailymed_url        TEXT,

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

COMMENT ON TABLE drug_labels IS
    'One SPL prescription label per row. Same generic_name_norm may appear across many manufacturers (many ids).';
COMMENT ON COLUMN drug_labels.id IS
    'openFDA record id (spl document). Unique per label version. Use as FK and Qdrant label_id.';
COMMENT ON COLUMN drug_labels.set_id IS
    'SPL set id — groups revisions of the same label lineage. Not used to join across manufacturers.';
COMMENT ON COLUMN drug_labels.generic_name_norm IS
    'Normalized generic_name for grouping and preflight (lowercase, trimmed). Joins to drug_products.';
COMMENT ON COLUMN drug_labels.ingestion_status IS
    'Pipeline state: pending → sections_inserted → embedded (or failed). Use for resume after crash.';

CREATE INDEX idx_drug_labels_generic_name_norm ON drug_labels (generic_name_norm);
CREATE INDEX idx_drug_labels_ingestion_status ON drug_labels (ingestion_status);
CREATE INDEX idx_drug_labels_effective_time ON drug_labels (effective_time DESC);
CREATE INDEX idx_drug_labels_has_boxed_warning ON drug_labels (has_boxed_warning) WHERE has_boxed_warning;
CREATE INDEX idx_drug_labels_manufacturer_name ON drug_labels USING GIN (manufacturer_name);
CREATE INDEX idx_drug_labels_brand_name ON drug_labels USING GIN (brand_name);
CREATE INDEX idx_drug_labels_substance_name ON drug_labels USING GIN (substance_name);
CREATE INDEX idx_drug_labels_pharm_class_epc ON drug_labels USING GIN (pharm_class_epc);
CREATE INDEX idx_drug_labels_set_id ON drug_labels (set_id);

-- Trigram index for fuzzy drug name search in preflight / resolver
CREATE INDEX idx_drug_labels_generic_name_norm_trgm
    ON drug_labels USING GIN (generic_name_norm gin_trgm_ops);

-- ---------------------------------------------------------------------------
-- label_sections
-- Full text of each narrative section per label (one row per label + section).
-- ---------------------------------------------------------------------------
CREATE TABLE label_sections (
    label_id            TEXT NOT NULL REFERENCES drug_labels (id) ON DELETE CASCADE,
    section_name        TEXT NOT NULL,

    content             TEXT NOT NULL,
    content_raw         TEXT,
    char_count          INTEGER NOT NULL DEFAULT 0,
    is_embedded         BOOLEAN NOT NULL DEFAULT FALSE,

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    PRIMARY KEY (label_id, section_name)
);

COMMENT ON TABLE label_sections IS
    'Cleaned section text from each label. Source for display, SQL keyword search, and Qdrant chunking.';
COMMENT ON COLUMN label_sections.is_embedded IS
    'Auto-set true when every label_chunks row for this (label_id, section_name) has embedding_status = embedded.';

CREATE INDEX idx_label_sections_section_name ON label_sections (section_name);
CREATE INDEX idx_label_sections_label_section ON label_sections (label_id, section_name);

-- Full-text search on section body (optional; useful before / alongside vectors)
CREATE INDEX idx_label_sections_content_fts
    ON label_sections USING GIN (to_tsvector('english', content));

-- ---------------------------------------------------------------------------
-- embedding_sections
-- Whitelist of SPL section names that are chunked and sent to the embedding pipeline.
-- ---------------------------------------------------------------------------
CREATE TABLE embedding_sections (
    section_name        TEXT PRIMARY KEY
);

INSERT INTO embedding_sections (section_name) VALUES
    ('warnings_and_cautions'),
    ('clinical_pharmacology'),
    ('adverse_reactions'),
    ('warnings'),
    ('drug_interactions'),
    ('boxed_warning'),
    ('indications_and_usage'),
    ('contraindications');

COMMENT ON TABLE embedding_sections IS
    'Only these section_name values may appear in label_chunks (vector embedding subset).';

-- ---------------------------------------------------------------------------
-- label_chunks
-- Chunked text ready for embedding (subset of label_sections).
-- Embedding key = label_chunks.id (UUID). Qdrant upsert joins drug_labels for payload.
-- label_sections.is_embedded is synced by trigger when all chunks for that section are embedded.
-- ---------------------------------------------------------------------------
CREATE TABLE label_chunks (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    label_id            TEXT NOT NULL REFERENCES drug_labels (id) ON DELETE CASCADE,
    section_name        TEXT NOT NULL REFERENCES embedding_sections (section_name),

    chunk_index         INTEGER NOT NULL,
    chunk_count         INTEGER NOT NULL,
    content             TEXT NOT NULL,
    char_start          INTEGER,
    char_end            INTEGER,

    embedding_status    TEXT NOT NULL DEFAULT 'pending'
        CHECK (embedding_status IN ('pending', 'batched', 'embedded', 'failed')),

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    UNIQUE (label_id, section_name, chunk_index),
    FOREIGN KEY (label_id, section_name)
        REFERENCES label_sections (label_id, section_name) ON DELETE CASCADE
);

COMMENT ON TABLE label_chunks IS
    'One row per embeddable text chunk. Embed pending rows; upsert vectors to Qdrant by id.';
COMMENT ON COLUMN label_chunks.id IS
    'Stable id for embedding API custom_id and Qdrant point id / payload join.';
COMMENT ON COLUMN label_chunks.embedding_status IS
    'pending → batched (JSONL sent) → embedded (in Qdrant) or failed.';

CREATE INDEX idx_label_chunks_embedding_status ON label_chunks (embedding_status);
CREATE INDEX idx_label_chunks_label_id ON label_chunks (label_id);
CREATE INDEX idx_label_chunks_section_name ON label_chunks (section_name);
CREATE INDEX idx_label_chunks_label_section ON label_chunks (label_id, section_name);

CREATE TRIGGER trg_label_chunks_updated_at
    BEFORE UPDATE ON label_chunks
    FOR EACH ROW EXECUTE PROCEDURE set_updated_at();

-- When all chunks for a section are embedded, flip label_sections.is_embedded (single source of truth).
CREATE OR REPLACE FUNCTION sync_label_section_is_embedded()
RETURNS TRIGGER AS $$
DECLARE
    v_label_id TEXT;
    v_section_name TEXT;
BEGIN
    v_label_id := COALESCE(NEW.label_id, OLD.label_id);
    v_section_name := COALESCE(NEW.section_name, OLD.section_name);

    UPDATE label_sections ls
    SET is_embedded = NOT EXISTS (
        SELECT 1
        FROM label_chunks c
        WHERE c.label_id = ls.label_id
          AND c.section_name = ls.section_name
          AND c.embedding_status IS DISTINCT FROM 'embedded'
    )
    WHERE ls.label_id = v_label_id
      AND ls.section_name = v_section_name;

    RETURN COALESCE(NEW, OLD);
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_label_chunks_sync_section_embedded
    AFTER INSERT OR UPDATE OF embedding_status OR DELETE ON label_chunks
    FOR EACH ROW EXECUTE PROCEDURE sync_label_section_is_embedded();

-- ---------------------------------------------------------------------------
-- drug_products
-- Preflight summary: one row per normalized generic drug name (~3,600 rows).
-- Built during JSONL ingest from aggregates over drug_labels.
-- ---------------------------------------------------------------------------
CREATE TABLE drug_products (
    generic_name_norm   TEXT PRIMARY KEY,
    display_name        TEXT NOT NULL,

    manufacturer_count  INTEGER NOT NULL DEFAULT 0,
    manufacturers       TEXT[] NOT NULL DEFAULT '{}',
    label_count         INTEGER NOT NULL DEFAULT 0,

    brand_names         TEXT[] NOT NULL DEFAULT '{}',
    substance_names     TEXT[] NOT NULL DEFAULT '{}',

    has_any_boxed_warning BOOLEAN NOT NULL DEFAULT FALSE,
    latest_effective_time DATE,

    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

COMMENT ON TABLE drug_products IS
    'Aggregated view per generic drug for mandatory preflight (manufacturer_count, manufacturer list).';
COMMENT ON COLUMN drug_products.manufacturer_count IS
    'COUNT(DISTINCT manufacturer) for this generic_name_norm; >1 triggers multi-manufacturer flow.';
COMMENT ON COLUMN drug_products.label_count IS
    'Total drug_labels rows for this generic (may exceed manufacturer_count due to versions).';

CREATE INDEX idx_drug_products_manufacturer_count ON drug_products (manufacturer_count);
CREATE INDEX idx_drug_products_display_name_trgm
    ON drug_products USING GIN (display_name gin_trgm_ops);

-- ---------------------------------------------------------------------------
-- updated_at trigger
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE TRIGGER trg_drug_labels_updated_at
    BEFORE UPDATE ON drug_labels
    FOR EACH ROW EXECUTE PROCEDURE set_updated_at();

CREATE TRIGGER trg_drug_products_updated_at
    BEFORE UPDATE ON drug_products
    FOR EACH ROW EXECUTE PROCEDURE set_updated_at();

-- ---------------------------------------------------------------------------
-- Helpful views (optional convenience for app / tools)
-- ---------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_label_with_product AS
SELECT
    l.*,
    p.manufacturer_count,
    p.manufacturers AS product_manufacturers
FROM drug_labels l
JOIN drug_products p ON p.generic_name_norm = l.generic_name_norm;

CREATE OR REPLACE VIEW v_preflight AS
SELECT
    generic_name_norm,
    display_name,
    manufacturer_count,
    manufacturers,
    label_count,
    has_any_boxed_warning,
    latest_effective_time,
    CASE
        WHEN manufacturer_count > 1 THEN 'multi_manufacturer'
        WHEN manufacturer_count = 1 THEN 'single_manufacturer'
        ELSE 'unknown'
    END AS preflight_mode
FROM drug_products;
