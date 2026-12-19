# Operations

## Processes

| process | command | scale |
|---|---|---|
| API | `conductor serve --no-embedded-worker` | stateless; any number behind a load balancer |
| worker | `conductor worker` | horizontally; `CONDUCTOR_WORKER_CONCURRENCY` activations each |
| migrations | `conductor migrate` (idempotent, advisory-locked) | once per deploy (k8s Job) |
| all-in-one (dev) | `conductor serve --embedded-worker` | one process |

Workers drain on SIGTERM: they stop claiming, give running activations up to 20 s, then cancel them, which
releases their leases so another worker resumes immediately. A hard kill is also safe: the lease expires
after `CONDUCTOR_LEASE_TTL` (30 s) and the run resumes from its last recorded activity.

## Configuration

All settings are environment variables `CONDUCTOR_*` (see `.env.example` and `src/conductor/settings.py`).
Important ones: `DATABASE_URL`, `API_KEYS` (`key:tenant,...`), `LLM_PROVIDER`, `DEFAULT_MODEL`,
`DEFAULT_MAX_COST_USD`, `LEASE_TTL`, `WORKER_CONCURRENCY`, `SANDBOX_BACKEND`, `MCP_CONFIG`,
`MCP_ALLOWED_HOSTS`, `OTEL_ENDPOINT`.

Credentials for Claude: locally `ant auth login` (or `ANTHROPIC_API_KEY`); in containers an API key from a
secret. Without credentials the `auto` provider falls back to the offline scripted model and logs a
warning; set `CONDUCTOR_LLM_PROVIDER=anthropic` in production so a missing key fails loudly.

## Security

* API keys are compared in constant time and map to tenants; every run query is tenant-scoped.
  `/mcp` and `/a2a` need the same keys; the A2A agent card is public by design.
* Model-written code runs in the sandbox. The process sandbox is defence in depth (rlimits, no network
  where user namespaces exist, killed process group, capped output); use `SANDBOX_BACKEND=docker`
  (optionally with gVisor) as the isolation boundary in production.
* Tool approvals are enforced by the engine, not by the prompt: a tool with `requires_approval` cannot run
  until a human answers.
* Containers run as UID 10001 with a read-only root filesystem and no capabilities.

## Observability

* **Metrics** (`/metrics` on the API, `:9100` on workers): runs started/finished by status, steps,
  activity latency by kind, LLM calls / tokens (input, output, cache read/write) / USD by model, claims,
  leases lost, queue depth by status. Grafana dashboard and alert rules in `deploy/`.
* **Traces** (OTLP, `CONDUCTOR_OTEL_ENDPOINT`): activation → step → node → `chat <model>` spans with
  OpenTelemetry GenAI attributes (`gen_ai.request.model`, `gen_ai.usage.*`, `gen_ai.agent.name`).
* **Logs**: JSON with `CONDUCTOR_LOG_JSON=true`.
* **The event log** is the most detailed trace of all: `GET /v1/runs/{id}/events` or the UI.

## Runbook

| symptom | check |
|---|---|
| runs stuck `pending` | are workers up and claiming (`conductor_claims_total`)? do they have the workflow version (`run.workflow_key`)? |
| runs stuck `waiting` | `GET /v1/interrupts` (humans), `wake_at` (timers), signals the workflow waits for |
| `leases_lost` rising | DB latency, long event-loop stalls (blocking code in a node), or TTL too low |
| `nondeterminism` failures | node code changed under live runs: bump the workflow version, keep the old one registered until its runs drain |
| `budget_exceeded` | fork the run from its last checkpoint with a larger budget |
| `crash_loop` | a node crashes its worker process (OOM, segfault): inspect the last events, fix, fork |
