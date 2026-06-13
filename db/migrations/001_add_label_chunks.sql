-- Deprecated: use db/migrations/002_embedding_sections_and_sync.sql instead.
-- Kept for reference. Fresh installs: use db/sql_schema.sql.

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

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
