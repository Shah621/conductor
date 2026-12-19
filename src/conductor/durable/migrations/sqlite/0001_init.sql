CREATE TABLE IF NOT EXISTS conductor_runs (
    id                 TEXT PRIMARY KEY,
    workflow           TEXT NOT NULL,
    version            TEXT NOT NULL,
    workflow_key       TEXT NOT NULL,
    tenant             TEXT NOT NULL DEFAULT 'default',
    status             TEXT NOT NULL,
    priority           INTEGER NOT NULL DEFAULT 0,
    input              TEXT NOT NULL,
    output             TEXT,
    error              TEXT,
    parent_id          TEXT,
    idempotency_key    TEXT,
    labels             TEXT NOT NULL DEFAULT '{}',
    budget             TEXT,
    usage              TEXT NOT NULL DEFAULT '{}',
    pending_interrupts TEXT NOT NULL DEFAULT '[]',
    wake_at            TEXT,
    lease_owner        TEXT,
    lease_epoch        INTEGER NOT NULL DEFAULT 0,
    lease_expires_at   TEXT,
    crash_count        INTEGER NOT NULL DEFAULT 0,
    last_seq           INTEGER NOT NULL DEFAULT 0,
    cancel_requested   INTEGER NOT NULL DEFAULT 0,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL,
    completed_at       TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS conductor_runs_idem ON conductor_runs (tenant, idempotency_key)
    WHERE idempotency_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS conductor_runs_queue ON conductor_runs (status, priority DESC, created_at);
CREATE INDEX IF NOT EXISTS conductor_runs_tenant ON conductor_runs (tenant, created_at DESC);
CREATE INDEX IF NOT EXISTS conductor_runs_parent ON conductor_runs (parent_id);

CREATE TABLE IF NOT EXISTS conductor_events (
    run_id TEXT NOT NULL REFERENCES conductor_runs (id) ON DELETE CASCADE,
    seq    INTEGER NOT NULL,
    type   TEXT NOT NULL,
    data   TEXT NOT NULL,
    ts     TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
) WITHOUT ROWID;
