"""Two workflows built from the prebuilt patterns: an evaluator-optimizer writer and an
orchestrator-workers research team."""

from __future__ import annotations

from typing import Any

from conductor.agents import Agent
from conductor.agents.patterns import evaluator_optimizer_workflow, orchestrator_workers_workflow
from conductor.graph.workflow import Workflow
from conductor.llm import LLMRequest
from conductor.llm import scripted as s
from conductor.workflows.research import _KB

BRIEF_WRITER = Agent(
    name="brief_writer", instructions="You write crisp one-paragraph executive briefs.", effort="low", max_turns=2
)
BRIEF_CRITIC = Agent(
    name="brief_critic",
    instructions="You check briefs: under 120 words, one clear "
    "recommendation, no jargon. Accept only if all three hold.",
    effort="low",
    max_turns=2,
)
TEAM_PLANNER = Agent(
    name="team_planner",
    instructions="Split the task into 2-4 independent research subtasks.",
    effort="medium",
    max_turns=2,
)
TEAM_WORKER = Agent(
    name="team_worker",
    instructions="Research your subtask with the search tools and report in under 120 words with [doc-id] citations.",
    tools=[_KB],
    effort="low",
    max_turns=6,
)
TEAM_SYNTH = Agent(
    name="team_synthesizer",
    instructions="Combine the worker results into one coherent answer with a short summary first.",
    effort="medium",
    max_turns=2,
)


def workflows() -> list[Workflow]:
    return [
        evaluator_optimizer_workflow(
            BRIEF_WRITER,
            BRIEF_CRITIC,
            name="executive_brief",
            description="Writer/critic loop for executive briefs.",
            max_rounds=3,
        ),
        orchestrator_workers_workflow(
            TEAM_PLANNER,
            TEAM_WORKER,
            TEAM_SYNTH,
            name="research_team",
            description="Planner fans out to parallel workers; a synthesizer joins.",
        ),
    ]


def _writer(req: LLMRequest) -> Any:
    text = s.first_user_text(req)
    if "Reviewer feedback" in text:
        return "Recommendation: adopt durable execution for agent workflows. It removes lost work and duplicate side effects."
    return (
        "This brief examines several considerations in considerable depth, covering architecture, operations, "
        "costs and organisational aspects of the proposal in detail."
    )


def _critic(req: LLMRequest) -> Any:
    draft = s.first_user_text(req)
    ok = "Recommendation:" in draft
    return {"accept": ok, "feedback": "" if ok else "Lead with one clear recommendation and cut the filler."}


def _planner(req: LLMRequest) -> Any:
    task = s.first_user_text(req)
    return {
        "subtasks": [
            {"id": "a", "instructions": f"Background on: {task}"},
            {"id": "b", "instructions": f"Risks of: {task}"},
        ]
    }


def _synth(req: LLMRequest) -> Any:
    return (
        "Summary: "
        + " ".join(line for line in s.first_user_text(req).splitlines() if line and not line.startswith("#"))[:600]
    )


def scripted_policies() -> dict[str, Any]:
    from conductor.workflows.research import _researcher

    return {
        "brief_writer": _writer,
        "brief_critic": _critic,
        "team_planner": _planner,
        "team_worker": _researcher,
        "team_synthesizer": _synth,
    }
