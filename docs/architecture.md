# Architecture

```mermaid
flowchart LR
    subgraph Clients
      UI[Web UI] & CLI[conductor CLI] & MCPC[Claude Desktop / Code<br/>via MCP] & A2AC[Other agents<br/>via A2A]
    end
    subgraph API["API (FastAPI, stateless, N replicas)"]
      REST[/v1 runs, interrupts, fork, SSE/] & MCPS[/mcp: Streamable HTTP/] & A2AS[/a2a: JSON-RPC + agent card/]
    end
    DB[(PostgreSQL<br/>runs + event log<br/>= queue)]
    subgraph Workers["Workers (N replicas)"]
      ENG[Engine: claim, replay,<br/>supersteps, leases] --> AG[Agent loop<br/>tools, approvals, budgets]
    end
    Clients --> API --> DB
    DB <-- "SKIP LOCKED claims,<br/>fenced appends,<br/>LISTEN/NOTIFY" --> ENG
    AG --> CLAUDE[Claude API<br/>streaming, caching,<br/>refusal fallback]
    AG --> MCPT[MCP servers] & A2AR[Remote A2A agents] & SBX[Sandbox<br/>process / Docker]
```

## Components

| package | role |
|---|---|
| `graph/` | `Graph` builder (nodes, edges, routers, joins, `Send`, `Command`), reducers, compiled `Workflow` (pure state-transition logic, Mermaid export, structural hash) |
| `durable/` | event types, `History` fold, `NodeContext` (the durable API), `Engine`/`Activation` (supersteps, replay, retries, waiting, cancellation), budgets, registry, stores (SQLite, PostgreSQL) |
| `llm/` | `LLMRequest`/`LLMResponse`, the Claude provider (official SDK), the offline scripted provider, a mock Messages API, price table |
| `agents/` | `@tool`, the durable agent loop, handoffs, agents-as-tools, prebuilt patterns (supervisor, orchestrator-workers, evaluator-optimizer) |
| `mcp/` | MCP toolsets for agents (client), conductor as an MCP server, a demo knowledge-base server |
| `a2a/` | conductor as an A2A agent (official `a2a-sdk`), remote A2A agents as tools |
| `sandbox/` | `run_python` tool over a process sandbox (rlimits, netns) or Docker (no network, read-only, non-root) |
| `evals/` | suites, graders (outcome, trajectory, LLM judge), pass^k / pass@k, the helpdesk environment |
| `server/`, `worker.py`, `cli.py`, `ui/` | the deployable processes |

## Design decisions

**Event sourcing over snapshots-only checkpointing.** LangGraph-style checkpointers persist state at step
boundaries; a crash mid-step re-runs the whole step, including every LLM call made so far. Recording each
activity as it completes (Temporal-style) makes recovery resume *inside* a step. The log also gives an
audit trail of every model call, tool call and human decision, plus time travel and forking.

**The database is the queue.** One transactional store for log, state and queue means a run's status
change and its events commit atomically: no outbox, no broker, no dual-write bugs. PostgreSQL `SKIP LOCKED`
scales to many workers; `LISTEN/NOTIFY` removes polling latency. SQLite serves development and single-node
installs with the same code.

**We own the agent loop.** An SDK tool runner cannot record each turn, pause for approval inside a turn,
or replay. The loop is small and follows the Messages API rules: all tool results of a turn in one user
message, no forced `tool_choice`, `max_tokens`/`refusal` checked before running tools, model-supplied tool
inputs validated before execution.

**Claude request shaping.** Adaptive thinking with an explicit `effort` per agent (planners `medium`,
workers `low`); streaming for every call; one cache breakpoint on the static system prompt plus automatic
caching of the conversation tail; thinking blocks stored verbatim and passed back unchanged;
server-side refusal fallback on by default; optional server-side compaction and task budgets.

**Isolated contexts between agents.** Thinking blocks are bound to the conversation that produced them,
and another agent's tool calls reference tools the next agent doesn't have. Agents that take over a
shared conversation therefore receive a text-only transcript; delegated sub-agents start fresh and
return only their answer.

**Offline-first testing.** A scripted provider and a mock Messages API (driven by the same per-agent
scripts) make every workflow, the eval suite and the smoke test run without an API key. The provider tests
drive the real Anthropic SDK against the mock to check request shaping.
