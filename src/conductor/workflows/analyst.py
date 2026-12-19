"""Data analyst: one agent that answers quantitative questions by writing and running Python in the
sandbox, with the knowledge-base MCP tools for context. Code execution can require approval
(`require_code_approval`)."""

from __future__ import annotations

import re
from typing import Annotated, Any

from pydantic import BaseModel, Field

from conductor.agents import Agent, run_agent
from conductor.durable.context import NodeContext
from conductor.graph import END, START, Graph, messages
from conductor.graph.workflow import Workflow
from conductor.llm import LLMRequest
from conductor.llm import scripted as s
from conductor.sandbox.tool import python_tool
from conductor.workflows.research import _KB

ANALYST = Agent(
    name="analyst",
    description="Answers quantitative questions by running Python in a sandbox.",
    instructions="You are a careful data analyst. For anything numeric, write a short Python program, run it "
    "with run_python and base your answer on its output; never compute large results in your head. Explain "
    "the result in two or three sentences and show the key number.",
    tools=[python_tool(), _KB],
    effort="medium",
    max_turns=8,
)
ANALYST_GATED = Agent(**{**ANALYST.__dict__, "tools": [python_tool(requires_approval=True), _KB]})


class AnalystState(BaseModel):
    question: str
    require_code_approval: bool = False
    messages: Annotated[list[dict[str, Any]], messages] = Field(default_factory=list)
    answer: str | None = None


async def analyse(state: AnalystState, ctx: NodeContext) -> dict[str, Any]:
    agent = ANALYST_GATED if state.require_code_approval else ANALYST
    res = await run_agent(ctx, agent, [{"role": "user", "content": state.question}])
    return {"messages": res.new_messages, "answer": res.text}


def workflows() -> list[Workflow]:
    g = Graph(
        AnalystState,
        name="data_analyst",
        version="1",
        description="Quantitative Q&A with sandboxed Python execution and MCP knowledge tools.",
    )
    g.add_node("analyse", analyse)
    g.add_edge(START, "analyse")
    g.add_edge("analyse", END)
    return [
        g.compile(
            a2a=True,
            tags=["code-execution", "sandbox"],
            output=lambda st: {"answer": st.answer},
            examples=[{"question": "What is the mean and standard deviation of 3, 7, 7, 19, 24?"}],
        )
    ]


def _analyst(req: LLMRequest) -> Any:
    results = s.tool_results(req)
    if not results:
        nums = re.findall(r"-?\d+(?:\.\d+)?", s.first_user_text(req))
        code = (
            "import statistics as st\n"
            f"xs = [{', '.join(nums) or '0'}]\n"
            "print(f'n={len(xs)} mean={st.mean(xs):.4f} stdev={st.pstdev(xs):.4f} min={min(xs)} max={max(xs)}')\n"
        )
        return s.tool_call("run_python", {"code": code})
    out = s.parse_json_result(results[-1]["content"])
    if isinstance(out, dict):
        return f"Result from the sandbox: {str(out.get('stdout', '')).strip() or out.get('stderr', '')}"
    return f"Result: {out}"


def scripted_policies() -> dict[str, Any]:
    return {"analyst": _analyst}
