# Agent evaluation

`conductor eval SUITE.yaml` runs every task *k* times through the real engine (same code path as
production), against a fresh environment per trial, and grades outcomes.

* **Outcome first.** In the helpdesk suite (a tau-bench-style world of customers, orders and refunds),
  the main check is the final database state: was the right order refunded by the right amount, once?
  Wording barely matters; actions do.
* **Trajectory checks**: tools that must / must not be called, and order constraints.
* **LLM judge** (structured verdict) only for what code cannot check. Offline, a keyword judge stands in.
* **Reliability**: pass^k = P(all k trials succeed), the metric tau-bench introduced for agents that take
  actions, alongside pass@k, a Wilson 95% interval on the success rate, cost per trial and latency
  percentiles.
* Interrupts are answered by the suite's approval policy (for example: approve refunds), so suites also
  test the human-in-the-loop paths.

```bash
conductor eval configs/evals/helpdesk.yaml --trials 8 --out reports/
conductor eval configs/evals/helpdesk.yaml --min-pass-hat-1 0.9   # CI gate: exit 1 below the bar
```

With the offline scripted model every trial is deterministic, so pass^k is 1.0 by construction; that
suite run checks the harness, the environment and the graders. Meaningful numbers come from running it
against Claude:

| model / effort | tasks | pass^1 | pass^4 | mean $ / trial |
|---|---|---|---|---|
| fill in from `reports/helpdesk-v1.md` | | | | |
