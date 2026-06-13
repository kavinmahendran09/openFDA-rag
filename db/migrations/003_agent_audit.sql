-- Agent / API audit — one table, one row per user question
-- Run after db/sql_schema.sql:
--   psql -h localhost -U postgres -d openfda_rag -f db/migrations/003_agent_audit.sql
--
-- If you already applied an older 003 with multiple tables, drop them first:
--   DROP VIEW IF EXISTS v_agent_run_audit CASCADE;
--   DROP TABLE IF EXISTS agent_artifacts, comparison_rows, comparison_runs,
--     export_files, agent_run_events, agent_runs CASCADE;

CREATE TABLE agent_chat_log (
    id                          UUID PRIMARY KEY DEFAULT gen_random_uuid(),

    -- Request
    user_query                  TEXT NOT NULL,
    request_metadata            JSONB NOT NULL DEFAULT '{}'::jsonb,

    -- Lifecycle
    status                      TEXT NOT NULL DEFAULT 'running'
        CHECK (status IN ('running', 'completed', 'failed', 'cancelled')),
    started_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at                TIMESTAMPTZ,
    duration_ms                 INTEGER,

    -- Resolved drug context
    resolved_generic_name_norm  TEXT,
    preflight                   JSONB,

    -- Planner (LLM #1)
    plan_json                   JSONB,
    plan_raw_text               TEXT,
    plan_model                  TEXT,
    plan_duration_ms            INTEGER,
    plan_token_usage            JSONB,

    -- Executor summary
    step_count                  INTEGER NOT NULL DEFAULT 0,
    tool_call_count             INTEGER NOT NULL DEFAULT 0,
    tool_success_count          INTEGER NOT NULL DEFAULT 0,
    tool_error_count            INTEGER NOT NULL DEFAULT 0,
    llm_call_count              INTEGER NOT NULL DEFAULT 0,
    worker_llm_count            INTEGER NOT NULL DEFAULT 0,

    -- Every tool invocation: [{ "seq", "tool", "args", "output", "status", "duration_ms", "error" }, ...]
    tool_results                JSONB NOT NULL DEFAULT '[]'::jsonb,

    -- Comparison workers (if create_comparison_table ran):
    -- [{ "manufacturer_name", "label_id", "summary", "duration_ms", "model" }, ...]
    worker_summaries            JSONB NOT NULL DEFAULT '[]'::jsonb,

    -- Append-only timeline — log every step, nothing omitted:
    -- [{ "seq", "event_type", "phase", "at", "tool_name", "llm_role", "input", "output",
    --     "text_content", "duration_ms", "status", "error" }, ...]
    event_timeline              JSONB NOT NULL DEFAULT '[]'::jsonb,

    -- Synthesizer (LLM #2)
    synthesis_raw_text          TEXT,
    final_answer                TEXT,
    synthesis_model             TEXT,
    synthesis_duration_ms       INTEGER,
    synthesis_token_usage       JSONB,

    -- Response / artifacts (what the API returned)
    response_json               JSONB,
    table_created               BOOLEAN NOT NULL DEFAULT FALSE,
    table_type                  TEXT,
    table_row_count             INTEGER,
    table_truncated             BOOLEAN,
    table_total_count           INTEGER,
    comparison_table            JSONB,
        -- { "columns", "rows" } snapshot returned to client
    export_created              BOOLEAN NOT NULL DEFAULT FALSE,
    export_id                   UUID,
    export_filename             TEXT,
    export_path                 TEXT,
    export_url                  TEXT,
    export_row_count            INTEGER,

    citations                   JSONB NOT NULL DEFAULT '[]'::jsonb,

    -- Failure
    error_message               TEXT,
    error_detail                JSONB,

    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

COMMENT ON TABLE agent_chat_log IS
    'One row per POST /chat. All steps, LLM I/O, tools, table, and export in JSONB columns + summary scalars.';
COMMENT ON COLUMN agent_chat_log.event_timeline IS
    'Ordered list of every step (preflight, plan, each tool, each worker LLM, export, synthesis, errors).';
COMMENT ON COLUMN agent_chat_log.response_json IS
    'Exact API response body returned to the client.';

CREATE INDEX idx_agent_chat_log_status ON agent_chat_log (status);
CREATE INDEX idx_agent_chat_log_started_at ON agent_chat_log (started_at DESC);
CREATE INDEX idx_agent_chat_log_generic ON agent_chat_log (resolved_generic_name_norm)
    WHERE resolved_generic_name_norm IS NOT NULL;

CREATE TRIGGER trg_agent_chat_log_updated_at
    BEFORE UPDATE ON agent_chat_log
    FOR EACH ROW EXECUTE PROCEDURE set_updated_at();
