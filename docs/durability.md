# Durable execution semantics

conductor runs agent workflows the way Temporal runs workflows: the **event log is the source of truth**
and node code is **re-executed and replayed** instead of being kept alive in memory. This page states
exactly what is guaranteed.

## The log

Every run is an append-only sequence of events in `conductor_events` (PostgreSQL or SQLite):

| event | written when |
|---|---|
| `run.created` | the run is accepted (input, budget, workflow version, graph hash) |
| `step.started` | a superstep begins: the list of tasks (node + optional `Send` argument) |
| `activity.scheduled` | a durable call is about to execute (name, idempotency key) |
| `activity.completed` / `activity.failed` | its JSON result or final error, plus usage (tokens, $) |
| `task.interrupted` / `timer.started` | a task parks itself waiting for a human / a time |
| `signal.received` | external input arrives (interrupt answers, `shipped`, child results) |
| `task.completed` | a node finished: its state writes and routing decisions |
| `step.completed` | the barrier: the merged state, the next tasks, join barriers (a checkpoint) |
| `run.waiting` / `run.completed` / `run.failed` / `run.cancelled` | lifecycle |

State is never stored outside the log: the current state is the last `step.completed` (or `state.updated`).

## Replay

A task's durable calls (`ctx.activity`, `ctx.llm`, tool calls, `ctx.now()`, `ctx.interrupt`, `ctx.sleep`,
`ctx.wait_for_signal`, `ctx.call_child`) are numbered in call order within the task and attempt. When a
task re-executes (after a crash, an interrupt answer, a timer, or a node retry), each call looks up its
number in the log:

* **completed**: the recorded result is returned and nothing runs. An LLM call that finished before a
  crash is never paid for twice.
* **failed**: the recorded error is raised again, so the code takes the same path.
* **scheduled, never completed** (the worker died during the call): the call runs again with the
  **same idempotency key** (at-least-once). Pass `ctx.idempotency_key()` / `ToolContext.idempotency_key`
  to external APIs so they deduplicate. For side effects that cannot be deduplicated, use
  `at_most_once=True`: the run then pauses and asks a human whether the effect happened.

Concurrent branches inside one node (parallel tool calls, delegated sub-agents) get **scopes** named by a
stable id (the `tool_use` id from the recorded model response), so their numbering does not depend on
which branch finished first.

If replayed code makes a different call at a recorded position (the code changed under a live run), the
run fails with `nondeterminism` instead of silently mixing histories. Runs are pinned to the workflow
version they started on; workers only claim versions they have.

## Supersteps

Graphs execute in Pregel-style supersteps. All tasks of a step run concurrently. Their writes are applied
at the barrier in task order through each state field's reducer (`append`, `merge`, `add`, `messages`;
plain fields reject conflicting parallel writes). Only then are the routers evaluated, so routing is
deterministic. Completed tasks of an unfinished step are not re-run when the step resumes.

## Workers, leases and fencing

The runs table is also the queue. A worker *claims* a runnable run (pending, waiting with an elapsed
timer, or running with an expired lease) with `FOR UPDATE SKIP LOCKED` and gets a lease with an
incremented **epoch**. It heartbeats every TTL/3. Every append checks owner + epoch in the same
transaction, so a worker that paused past its lease (GC, network partition) gets `LeaseLostError` and
cannot corrupt the log the new owner is writing. A run that crashes its worker more than `max_crashes`
times fails as a crash loop instead of taking down the fleet.

**No lost wake-ups:** a worker may only park a run (`waiting`) if no signal or cancel arrived after it
last read the log; otherwise the run stays runnable. This check runs inside the same transaction as the
status change.

## Human-in-the-loop, timers, signals, children

* `ctx.interrupt(value)` records the question and suspends the task; the run's worker is released. The
  answer (`POST /v1/runs/{id}/interrupts/{iid}/resolve`) is a signal; the task re-executes and the call
  returns the answer. Tools with `requires_approval` use this, batching all approvals of one model turn.
* `ctx.sleep(s)` and `wait_for_signal(name, timeout=...)` store a wake time; any worker resumes the run
  when it is due (resolution ≈ poll interval).
* `ctx.call_child(workflow, input)` starts a child run (idempotently) and waits for its result signal.
  Cancelling a parent cancels its children.

## Budgets

`Budget(max_cost_usd, max_tokens, max_llm_calls, max_tool_calls, max_steps, max_duration_s)` is enforced
from usage folded out of the log, so limits survive crashes. Concurrent model calls **reserve** their
worst-case cost first, and each call's `max_tokens` is cut to what the remaining budget can pay for; a
call that cannot fit fails the run with `budget_exceeded` (its state up to the last checkpoint is kept and
can be forked with a bigger budget). Past `soft_limit` (default 80%), agents receive a mid-conversation
system message telling them to wrap up.

## Time travel

`GET /v1/runs/{id}/state?step=N` shows any checkpoint. `POST /v1/runs/{id}/fork` creates a new run that
shares the history up to a checkpoint, optionally with a state patch: rerun the tail with a fix, a new
prompt, or a larger budget, without repeating (or paying for) the steps before it.
