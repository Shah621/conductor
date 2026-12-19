# conductor

**Durable multi-agent orchestration.** Graph-based agent workflows on an event-sourced execution engine:
every model call, tool call and human decision is recorded as it happens, so runs survive crashes,
deploys and week-long pauses for approval, resume on any worker without repeating (or re-paying for)
finished work, and can be replayed, audited and forked.

```text
             ┌───────── plan ─────────┐
question ──► │ research │ research │ research │ (parallel, each with MCP tools)
             └──────────┬─────────────┘
                     write ◄──── review (structured verdict, ≤ 2 revisions)
                        │
                approve? (human, durable wait) ──► publish
```

## Highlights

| area | what you get |
|---|---|
| **Durable execution** | Event-sourced runs (PostgreSQL or SQLite); Temporal-style replay of recorded activities; at-least-once side effects with stable idempotency keys, or *at-most-once* with human resolution of in-flight effects after a crash; leases with epoch fencing; lost-wake-up protection; crash-loop detection; nondeterminism detection; version pinning |
| **Graph runtime** | Pregel/BSP supersteps; typed pydantic state with reducers; static, conditional and join edges; `Send` fan-out (map-reduce); `Command` handoffs; node retry policies; static breakpoints; child workflows; durable timers and signals |
| **Agents on Claude** | Own durable tool loop on the official Anthropic SDK: streaming, adaptive thinking with per-agent effort, prompt caching (static-prefix breakpoint + automatic tail), eager input streaming with input validation, structured outputs, server tools (web search), refusal fallback, optional compaction and task budgets, mid-conversation system messages |
| **Multi-agent patterns** | Handoffs with isolated contexts, supervisor with agents-as-tools, orchestrator-workers, evaluator-optimizer, simulated users |
| **Human-in-the-loop** | Approvals for any tool (`requires_approval=lambda args: ...`), batched per model turn, approve / reject / edit; an approvals inbox in the API, UI, MCP and A2A |
| **Protocols** | **MCP** both ways (agents use MCP servers; conductor *is* an MCP server for Claude Desktop/Code); **A2A v1.0** both ways (every workflow is an A2A skill, input-required maps to interrupts; remote agents are tools) |
| **Budgets** | USD, tokens, calls, steps and wall-clock limits enforced from the log; concurrent calls reserve worst-case cost; `max_tokens` capped to what's affordable; soft limit tells agents to wrap up |
| **Sandboxed code** | `run_python` in a process sandbox (rlimits, no network, killed process groups) or Docker (no network, read-only, non-root, gVisor-ready) |
| **Evals** | tau-bench-style suites graded on final environment state + trajectories + LLM judge; pass^k / pass@k with confidence intervals; CI gate |
| **Operations** | REST API + SSE event streams, web UI, time travel (state at any step, fork with patch), multi-tenant API keys, Prometheus metrics + Grafana dashboard + alerts, OpenTelemetry GenAI traces, Docker Compose, Kubernetes (KEDA autoscaling on queue depth) |

## Quick start

Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
make setup                     # uv sync --frozen
make test                      # 53 tests, ~30 s, no services or API key needed
make smoke                     # real processes: mock Claude API + API + 2 workers, a worker SIGKILLed
make demo                      # a research run in your terminal; you approve publication
```

Use Claude: sign in with `ant auth login` (or `export ANTHROPIC_API_KEY=...`). If Claude Code warns that its own `/login` is expiring, run `/login` first, otherwise Claude Code can switch to this sign-in and bill your Console account. Without credentials, everything runs on a deterministic offline model (logged at startup).

```bash
make dev                       # API + worker + UI on http://localhost:8000 (key: ck_dev_local_only_change_me)
docker compose up -d --build   # PostgreSQL + API + 2 workers + Prometheus + Grafana
```

### The API

```bash
KEY=ck_dev_local_only_change_me
curl -s localhost:8000/v1/runs -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d '{
  "workflow": "customer_support",
  "input": {"messages": [{"role": "user", "content": "I am ada@example.com, refund my headphones O-5001"}]},
  "budget": {"max_cost_usd": 0.50}, "wait_seconds": 30}'
# -> status "waiting": refunds over $100 need approval
curl -s localhost:8000/v1/interrupts -H "Authorization: Bearer $KEY"
curl -s localhost:8000/v1/runs/$RUN/interrupts/$IID/resolve -H "Authorization: Bearer $KEY" \
     -H 'Content-Type: application/json' -d '{"value": {"approved": true}}'
curl -N localhost:8000/v1/runs/$RUN/stream -H "Authorization: Bearer $KEY"   # live event log (SSE)
```

Endpoints: `POST/GET /v1/runs`, `GET /v1/runs/{id}` (`/events`, `/stream`, `/state?step=`, `/children`),
`PATCH /v1/runs/{id}/state`, `POST /v1/runs/{id}/signals/{name}`, `.../interrupts/{iid}/resolve`, `.../cancel`,
`.../fork`, `GET /v1/interrupts`, `GET /v1/workflows`, `/mcp`, `/a2a`, `/.well-known/agent-card.json`,
`/metrics`, OpenAPI at `/docs`.

### Claude Desktop / Claude Code (MCP)

```json
{"mcpServers": {"conductor": {"command": "uv", "args": ["run", "--no-sync", "--directory", "/path/to/conductor", "conductor", "mcp", "serve"]}}}
```

Tools: `list_workflows`, `start_run`, `get_run`, `list_pending_approvals`, `resolve_interrupt`, `cancel_run`.

## Writing a workflow

```python
from typing import Annotated
from pydantic import BaseModel, Field
from conductor import Agent, Graph, START, END, NodeContext, ToolContext, run_agent, tool
from conductor.graph import append

@tool(requires_approval=lambda a: a["amount"] > 100)
async def refund(order_id: str, amount: float, ctx: ToolContext) -> dict:
    """Refund an order.

    Args:
        order_id: The order.
        amount: USD.
    """
    return await payments.refund(order_id, amount, idempotency_key=ctx.idempotency_key)

agent = Agent(name="billing", instructions="You resolve billing issues.", tools=[refund], effort="medium")

class State(BaseModel):
    request: str
    notes: Annotated[list[str], append] = Field(default_factory=list)
    reply: str | None = None

async def handle(state: State, ctx: NodeContext) -> dict:
    result = await run_agent(ctx, agent, [{"role": "user", "content": state.request}])  # durable, budgeted
    await ctx.sleep(3600)                       # durable timer: survives restarts, holds no process
    return {"reply": result.text}

g = Graph(State, name="billing_desk")
g.add_node("handle", handle)
g.add_edge(START, "handle")
g.add_edge("handle", END)

def workflows():                                # register via CONDUCTOR_WORKFLOW_MODULES=my_module
    return [g.compile(a2a=True)]
```

Rule of thumb: anything non-deterministic goes through `ctx` (`activity`, `llm`, tools, `now`, `uuid`,
`random`, `interrupt`, `sleep`, `wait_for_signal`, `call_child`). See [docs/durability.md](docs/durability.md).

## Bundled workflows

| workflow | shows |
|---|---|
| `research_report` | structured planning, `Send` fan-out to parallel researchers using MCP tools (+ web search with Claude), writer/reviewer loop, human sign-off, idempotent publish |
| `customer_support` | triage → billing/shipping handoffs, tools over a real database, approvals for refunds > $100, exactly-once refunds, durable live chat or simulated customer |
| `data_analyst` | sandboxed Python execution (optionally approval-gated) + MCP knowledge base |
| `order_saga` | no LLM: reserve → charge (approval above a threshold) → wait for a `shipped` signal with a 3-day durable timeout → compensations in reverse |
| `executive_brief`, `research_team` | the prebuilt evaluator-optimizer and orchestrator-workers patterns |

## Evaluation

```bash
conductor eval configs/evals/helpdesk.yaml --trials 4     # pass^k, pass@k, cost, latency -> reports/
```

Outcome-graded (final database state), plus trajectory checks and an LLM judge. The offline model makes
it a deterministic harness test; run it with Claude to measure. No results are claimed here; fill in
[docs/evals.md](docs/evals.md) from your own runs.

## What is verified

* 53 unit / in-process end-to-end tests, among them:
  * crash recovery mid-activity with idempotency-key reuse;
  * lease fencing, lost-wake-up protection and nondeterminism detection;
  * parallel tool calls replayed after a crash;
  * approvals (approve, reject, edit) and budget caps;
  * the real Anthropic SDK against the mock Messages API (streaming, caching, betas, error mapping);
  * MCP and A2A round trips, and the HTTP API with auth, SSE and fork;
  * the sandbox limits and all bundled workflows.
* `make test-slow`: a worker process is SIGKILLed mid-run and another finishes it.
* `make smoke`: the full system over HTTP with real processes.
* CI also runs the PostgreSQL store tests, builds the Docker image and gates on the offline eval.

## Docs

[Architecture & design decisions](docs/architecture.md) · [Durability semantics](docs/durability.md) ·
[Operations & runbook](docs/operations.md) · [Evals](docs/evals.md)

## License

MIT
