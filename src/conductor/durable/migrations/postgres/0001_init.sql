CREATE TABLE IF NOT EXISTS conductor_runs (
    id                 TEXT PRIMARY KEY,
    workflow           TEXT NOT NULL,
    version            TEXT NOT NULL,
    workflow_key       TEXT NOT NULL,
    tenant             TEXT NOT NULL DEFAULT 'default',
    status             TEXT NOT NULL CHECK (status IN ('pending', 'running', 'waiting', 'completed', 'failed', 'cancelled')),
    priority           INTEGER NOT NULL DEFAULT 0,
    input              JSONB NOT NULL,
    output             JSONB,
    error              JSONB,
    parent_id          TEXT,
    idempotency_key    TEXT,
    labels             JSONB NOT NULL DEFAULT '{}'::jsonb,
    budget             JSONB,
    usage              JSONB NOT NULL DEFAULT '{}'::jsonb,
    pending_interrupts JSONB NOT NULL DEFAULT '[]'::jsonb,
    wake_at            TIMESTAMPTZ,
    lease_owner        TEXT,
    lease_epoch        BIGINT NOT NULL DEFAULT 0,
    lease_expires_at   TIMESTAMPTZ,
    crash_count        INTEGER NOT NULL DEFAULT 0,
    last_seq           BIGINT NOT NULL DEFAULT 0,
    cancel_requested   BOOLEAN NOT NULL DEFAULT FALSE,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at       TIMESTAMPTZ
);
CREATE UNIQUE INDEX IF NOT EXISTS conductor_runs_idem ON conductor_runs (tenant, idempotency_key)
    WHERE idempotency_key IS NOT NULL;
-- partial index: the queue scan only ever touches non-terminal runs
CREATE INDEX IF NOT EXISTS conductor_runs_queue ON conductor_runs (priority DESC, created_at)
    WHERE status IN ('pending', 'running', 'waiting');
CREATE INDEX IF NOT EXISTS conductor_runs_tenant ON conductor_runs (tenant, created_at DESC);
CREATE INDEX IF NOT EXISTS conductor_runs_parent ON conductor_runs (parent_id) WHERE parent_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS conductor_runs_inbox ON conductor_runs (tenant, updated_at DESC)
    WHERE status = 'waiting' AND pending_interrupts <> '[]'::jsonb;

CREATE TABLE IF NOT EXISTS conductor_events (
    run_id TEXT NOT NULL REFERENCES conductor_runs (id) ON DELETE CASCADE,
    seq    BIGINT NOT NULL,
    type   TEXT NOT NULL,
    data   JSONB NOT NULL,
    ts     TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (run_id, seq)
);
