"""Prebuilt multi-agent workflow shapes (each returns a compiled, durable `Workflow`).

* `react_workflow`: one tool-using agent.
* `supervisor_workflow`: a lead agent delegates to specialist agents exposed as tools; each specialist
  works in its own context window and returns only its result.
* `orchestrator_workers_workflow`: a planner splits the task into subtasks (structured output), the
  subtasks fan out in parallel (`Send`), and a synthesizer joins the results.
* `evaluator_optimizer_workflow`: a generator revises its draft until an evaluator accepts it.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, Field

from conductor.agents.agent import Agent, agent_node, as_tool, run_agent
from conductor.durable.context import NodeContext
from conductor.graph import END, START, Graph, Send, append, messages
from conductor.graph.workflow import Workflow


class ChatState(BaseModel):
    messages: Annotated[list[dict[str, Any]], messages] = Field(default_factory=list)
    output: Any = None


def _user_message(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def react_workflow(agent: Agent, *, name: str | None = None, description: str = "", a2a: bool = True) -> Workflow:
    g = Graph(ChatState, name=name or agent.name, description=description or agent.description)
    g.add_node("agent", agent_node(agent, output_key="output"))
    g.add_edge(START, "agent")
    g.add_edge("agent", END)
    return g.compile(a2a=a2a, examples=[{"messages": [_user_message("Hello!")]}])


def supervisor_workflow(
    supervisor: Agent, workers: list[Agent], *, name: str, description: str = "", a2a: bool = True
) -> Workflow:
    lead = Agent(**{**supervisor.__dict__, "tools": [*supervisor.tools, *(as_tool(w) for w in workers)]})
    g = Graph(ChatState, name=name, description=description)
    g.add_node("supervisor", agent_node(lead, output_key="output"))
    g.add_edge(START, "supervisor")
    g.add_edge("supervisor", END)
    return g.compile(a2a=a2a)


# --------------------------------------------------------------------------- orchestrator-workers
class Subtask(BaseModel):
    id: str = Field(description="Short identifier, e.g. 'q1'.")
    instructions: str = Field(description="Self-contained instructions for one worker.")


class Plan(BaseModel):
    subtasks: list[Subtask] = Field(description="Between 1 and 6 independent subtasks.")


class FanOutState(BaseModel):
    task: str
    plan: list[dict[str, Any]] = Field(default_factory=list)
    results: Annotated[list[dict[str, Any]], append] = Field(default_factory=list)
    output: str | None = None


def orchestrator_workers_workflow(
    planner: Agent,
    worker: Agent,
    synthesizer: Agent,
    *,
    name: str,
    description: str = "",
    max_subtasks: int = 6,
) -> Workflow:
    planner = Agent(**{**planner.__dict__, "output_type": Plan})

    async def plan(state: FanOutState, ctx: NodeContext) -> dict[str, Any]:
        res = await run_agent(ctx, planner, [_user_message(state.task)])
        subtasks = (res.output or {}).get("subtasks", [])[:max_subtasks]
        return {"plan": subtasks}

    def fan_out(state: FanOutState) -> list[Send]:
        return [
            Send("work", {"id": s["id"], "instructions": s["instructions"], "task": state.task}) for s in state.plan
        ]

    async def work(arg: dict[str, Any], ctx: NodeContext) -> dict[str, Any]:
        prompt = f"Overall task: {arg['task']}\n\nYour subtask ({arg['id']}): {arg['instructions']}"
        res = await run_agent(ctx, worker, [_user_message(prompt)])
        return {"results": [{"id": arg["id"], "result": res.text}]}

    async def synthesize(state: FanOutState, ctx: NodeContext) -> dict[str, Any]:
        parts = "\n\n".join(f"## {r['id']}\n{r['result']}" for r in sorted(state.results, key=lambda r: r["id"]))
        res = await run_agent(ctx, synthesizer, [_user_message(f"Task: {state.task}\n\nWorker results:\n\n{parts}")])
        return {"output": res.text}

    g = Graph(FanOutState, name=name, description=description)
    g.add_node("plan", plan)
    g.add_node("work", work)
    g.add_node("synthesize", synthesize)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", fan_out)
    g.add_edge("work", "synthesize")
    g.add_edge("synthesize", END)
    return g.compile(output=lambda s: {"output": s.output, "subtasks": len(s.plan)})


# --------------------------------------------------------------------------- evaluator-optimizer
class Verdict(BaseModel):
    accept: bool = Field(description="True if the draft fully meets the criteria.")
    feedback: str = Field(description="Concrete changes needed (empty if accepted).")


class RevisionState(BaseModel):
    task: str
    draft: str | None = None
    feedback: Annotated[list[str], append] = Field(default_factory=list)
    accepted: bool = False
    rounds: int = 0


def evaluator_optimizer_workflow(
    generator: Agent, evaluator: Agent, *, name: str, description: str = "", max_rounds: int = 3
) -> Workflow:
    evaluator = Agent(**{**evaluator.__dict__, "output_type": Verdict})

    async def generate(state: RevisionState, ctx: NodeContext) -> dict[str, Any]:
        prompt = (
            state.task
            if not state.draft
            else (
                f"Task: {state.task}\n\nYour previous draft:\n{state.draft}\n\nReviewer feedback:\n{state.feedback[-1]}\n\n"
                "Write the improved version."
            )
        )
        res = await run_agent(ctx, generator, [_user_message(prompt)])
        return {"draft": res.text, "rounds": state.rounds + 1}

    async def evaluate(state: RevisionState, ctx: NodeContext) -> dict[str, Any]:
        res = await run_agent(ctx, evaluator, [_user_message(f"Task: {state.task}\n\nDraft:\n{state.draft}")])
        verdict = res.output or {"accept": True, "feedback": ""}
        return {"accepted": bool(verdict["accept"]), "feedback": [verdict.get("feedback", "")]}

    def route(state: RevisionState) -> str:
        return END if state.accepted or state.rounds >= max_rounds else "generate"

    g = Graph(RevisionState, name=name, description=description)
    g.add_node("generate", generate)
    g.add_node("evaluate", evaluate)
    g.add_edge(START, "generate")
    g.add_edge("generate", "evaluate")
    g.add_conditional_edges("evaluate", route, {"generate": "generate", END: END})
    return g.compile(output=lambda s: {"draft": s.draft, "accepted": s.accepted, "rounds": s.rounds})
