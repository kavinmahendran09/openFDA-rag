-- Run in DBeaver on your existing openfda_rag database (after 001 or on top of current schema).
-- Adds: embedding_sections whitelist, FK on label_chunks, is_embedded sync trigger.

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ---------------------------------------------------------------------------
-- 1) Whitelist of sections to embed
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS embedding_sections (
    section_name TEXT PRIMARY KEY
);

INSERT INTO embedding_sections (section_name) VALUES
    ('warnings_and_cautions'),
    ('clinical_pharmacology'),
    ('adverse_reactions'),
    ('warnings'),
    ('drug_interactions'),
    ('boxed_warning'),
    ('indications_and_usage'),
    ('contraindications')
ON CONFLICT (section_name) DO NOTHING;

-- ---------------------------------------------------------------------------
-- 2) label_chunks (skip if you already ran 001_add_label_chunks.sql)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS label_chunks (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    label_id            TEXT NOT NULL REFERENCES drug_labels (id) ON DELETE CASCADE,
    section_name        TEXT NOT NULL,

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

CREATE INDEX IF NOT EXISTS idx_label_chunks_embedding_status ON label_chunks (embedding_status);
CREATE INDEX IF NOT EXISTS idx_label_chunks_label_id ON label_chunks (label_id);
CREATE INDEX IF NOT EXISTS idx_label_chunks_section_name ON label_chunks (section_name);
CREATE INDEX IF NOT EXISTS idx_label_chunks_label_section ON label_chunks (label_id, section_name);

-- Link section_name to whitelist (run after table exists)
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'label_chunks_section_name_fkey'
          AND conrelid = 'label_chunks'::regclass
    ) THEN
        ALTER TABLE label_chunks
            ADD CONSTRAINT label_chunks_section_name_fkey
            FOREIGN KEY (section_name) REFERENCES embedding_sections (section_name);
    END IF;
EXCEPTION
    WHEN duplicate_object THEN NULL;
END $$;

-- ---------------------------------------------------------------------------
-- 3) updated_at on label_chunks
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS trg_label_chunks_updated_at ON label_chunks;
CREATE TRIGGER trg_label_chunks_updated_at
    BEFORE UPDATE ON label_chunks
    FOR EACH ROW EXECUTE PROCEDURE set_updated_at();

-- ---------------------------------------------------------------------------
-- 4) Sync label_sections.is_embedded when all chunks for that section are done
--    (is_embedded lives only on label_sections; chunks use embedding_status)
-- ---------------------------------------------------------------------------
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

DROP TRIGGER IF EXISTS trg_label_chunks_sync_section_embedded ON label_chunks;
CREATE TRIGGER trg_label_chunks_sync_section_embedded
    AFTER INSERT OR UPDATE OF embedding_status OR DELETE ON label_chunks
    FOR EACH ROW EXECUTE PROCEDURE sync_label_section_is_embedded();
