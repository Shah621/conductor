#!/usr/bin/env bash
# End-to-end smoke test with real processes over real HTTP, no API key needed:
#   mock Claude API (real Anthropic SDK path) + API server + 2 workers on a shared SQLite database.
# Covers: a research run with human approval, a support refund, an order saga with a signal,
# killing a worker mid-run (SIGKILL) and recovery, the MCP and A2A endpoints, and the offline eval.
set -euo pipefail
cd "$(dirname "$0")/.."

RUN="uv run --no-sync"
WORK=$(mktemp -d "${TMPDIR:-/tmp}/conductor-smoke.XXXXXX")
API=http://127.0.0.1:${SMOKE_PORT:-8765}
KEY=ck_smoke_$(python3 -c 'import secrets; print(secrets.token_hex(8))')
PIDS=()
cleanup() { for p in "${PIDS[@]:-}"; do kill "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; rm -rf "$WORK"; }
trap cleanup EXIT

export CONDUCTOR_DATABASE_URL="sqlite:///$WORK/smoke.db" CONDUCTOR_LLM_PROVIDER=mock \
       CONDUCTOR_ANTHROPIC_BASE_URL=http://127.0.0.1:${SMOKE_MOCK_PORT:-9765} CONDUCTOR_API_KEYS="$KEY:smoke" \
       CONDUCTOR_DATA_DIR="$WORK/data" CONDUCTOR_HELPDESK_DB="$WORK/helpdesk.db" CONDUCTOR_POLL_INTERVAL=0.2 \
       CONDUCTOR_LEASE_TTL=3 CONDUCTOR_LOG_LEVEL=WARNING
H=(-H "Authorization: Bearer $KEY" -H "Content-Type: application/json")
step() { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
fail() { printf '\033[1;31mFAIL: %s\033[0m\n' "$*"; exit 1; }
json() { python3 -c "import json,sys; d=json.load(sys.stdin); print(eval(sys.argv[1], {'d': d}))" "$1"; }
wait_status() {  # run_id wanted_status timeout_s
  for _ in $(seq 1 $(( $3 * 5 ))); do
    s=$(curl -sf "${H[@]}" "$API/v1/runs/$1" | json 'd["status"]'); [ "$s" = "$2" ] && return 0; sleep 0.2
  done; fail "run $1 is $s, expected $2"
}

step "start the mock Claude API, the API server and two workers"
$RUN conductor migrate >/dev/null
$RUN conductor mock-anthropic --port "${SMOKE_MOCK_PORT:-9765}" & PIDS+=($!)
$RUN conductor serve --host 127.0.0.1 --port "${SMOKE_PORT:-8765}" --no-embedded-worker >"$WORK/api.log" 2>&1 & PIDS+=($!)
$RUN conductor worker --metrics-port 0 >"$WORK/w1.log" 2>&1 & W1=$!; PIDS+=($W1)
$RUN conductor worker --metrics-port 0 >"$WORK/w2.log" 2>&1 & PIDS+=($!)
for _ in $(seq 1 100); do curl -sf "$API/healthz" >/dev/null && break; sleep 0.2; done
curl -sf "$API/healthz" >/dev/null || { cat "$WORK/api.log"; fail "API did not start"; }

step "research report: plan, 3 parallel researchers over MCP, write, review, then wait for approval"
RID=$(curl -sf "${H[@]}" "$API/v1/runs" -d '{"workflow": "research_report", "input": {"question": "How does event sourcing help debugging?"}, "wait_seconds": 60}' | json 'd["id"]')
wait_status "$RID" waiting 60
IID=$(curl -sf "${H[@]}" "$API/v1/interrupts" | json '[i for i in d if i["run_id"]=="'"$RID"'"][0]["interrupts"][0]["interrupt_id"]')
curl -sf "${H[@]}" "$API/v1/runs/$RID/interrupts/$IID/resolve" -d '{"value": {"approved": true}}' >/dev/null
wait_status "$RID" completed 60
curl -sf "${H[@]}" "$API/v1/runs/$RID" | json '"cost $%.5f, %d model calls, %d cache-read tokens" % (d["usage"]["cost_usd"], d["usage"]["llm_calls"], d["usage"]["cache_read_tokens"])'

step "customer support: refund over \$100 needs approval, then happens exactly once"
SID=$(curl -sf "${H[@]}" "$API/v1/runs" -d '{"workflow": "customer_support", "input": {"messages": [{"role": "user", "content": "I am ada@example.com, refund my headphones O-5001 please"}]}, "wait_seconds": 30}' | json 'd["id"]')
wait_status "$SID" waiting 30
SIID=$(curl -sf "${H[@]}" "$API/v1/runs/$SID" | json 'd["pending_interrupts"][0]["interrupt_id"]')
curl -sf "${H[@]}" "$API/v1/runs/$SID/interrupts/$SIID/resolve" -d '{"value": {"approved": true}}' >/dev/null
wait_status "$SID" completed 30
curl -sf "${H[@]}" "$API/v1/runs/$SID" | json 'd["output"]["reply"]'

step "order saga: a worker is SIGKILLed while the run waits; the other worker finishes it on a signal"
OID=$(curl -sf "${H[@]}" "$API/v1/runs" -d '{"workflow": "order_saga", "input": {"order_id": "S-1", "sku": "KB", "amount": 99}, "wait_seconds": 20}' | json 'd["id"]')
wait_status "$OID" waiting 20
pkill -9 -P "$W1" || true   # the worker process itself (child of `uv run`), no cleanup
kill -9 "$W1" 2>/dev/null || true
curl -sf "${H[@]}" "$API/v1/runs/$OID/signals/shipped" -d '{"payload": {"tracking": "1Z-SMOKE"}}' >/dev/null
wait_status "$OID" completed 30
curl -sf "${H[@]}" "$API/v1/runs/$OID" | json 'd["output"]["log"]'

step "event stream (SSE), metrics, A2A agent card, MCP endpoint"
curl -sf -N --max-time 20 "${H[@]}" "$API/v1/runs/$OID/stream" >"$WORK/sse.txt" || true
grep -q "event: run.completed" "$WORK/sse.txt" || fail "SSE stream"
curl -sf "$API/metrics" >"$WORK/metrics.txt" && grep -q conductor_runs_started_total "$WORK/metrics.txt" || fail "metrics"
curl -sf "$API/.well-known/agent-card.json" | json '"agent card skills: " + ", ".join(s["id"] for s in d["skills"])'
curl -sf "${H[@]}" -H "Accept: application/json, text/event-stream" "$API/mcp/" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"smoke","version":"1"}}}' \
  >"$WORK/mcp.txt"
grep -q conductor "$WORK/mcp.txt" || fail "MCP initialize"

step "offline eval gate (pass^k on the helpdesk suite)"
CONDUCTOR_LLM_PROVIDER=scripted $RUN conductor eval configs/evals/helpdesk.yaml --trials 2 --out "$WORK/reports" --min-pass-hat-1 1.0 | tail -12

printf '\n\033[1;32mSMOKE PASSED\033[0m\n'
