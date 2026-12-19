"""Research report: plan -> parallel research -> draft -> review loop -> human approval -> publish.

* The planner's structured output fans out into one durable task per sub-question (`Send`), run in
  parallel and checkpointed individually: a crash during research re-runs only unfinished researchers.
* Researchers use tools from an MCP server (an in-process knowledge base by default) and, with real
  Claude and `CONDUCTOR_RESEARCH_WEB_SEARCH=true`, Anthropic's server-side web search.
* A reviewer (structured verdict) sends drafts back to the writer, at most `max_revisions` times.
* Publishing waits for a human: approve, or reject with feedback, which triggers another revision.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, Field

from conductor.agents import Agent, run_agent
from conductor.agents.patterns import Plan, Verdict
from conductor.durable.context import NodeContext
from conductor.graph import END, START, Graph, Send, append
from conductor.graph.workflow import Workflow
from conductor.llm import LLMRequest
from conductor.llm import scripted as s
from conductor.mcp.client import MCPToolset
from conductor.mcp.demo_server import build_server


class KnowledgeBase:
    """The `kb` MCP server from `CONDUCTOR_MCP_CONFIG` if configured, else the bundled in-process server."""

    async def resolve(self, ctx: NodeContext) -> list[Any]:
        toolset = ctx.services.mcp.get("kb") if ctx.services.mcp is not None else None
        if toolset is None:
            toolset = ctx.services.resources.get("mcp:kb")
            if toolset is None:
                toolset = MCPToolset("kb", build_server())
                ctx.services.resources["mcp:kb"] = toolset
        return await toolset.resolve(ctx)


_KB = KnowledgeBase()

WEB_SEARCH = {"type": "web_search_20260318", "name": "web_search", "max_uses": 5}


def _server_tools() -> list[dict[str, Any]]:
    return [WEB_SEARCH] if os.environ.get("CONDUCTOR_RESEARCH_WEB_SEARCH", "").lower() == "true" else []


PLANNER = Agent(
    name="research_planner",
    instructions="You plan research. Split the question into 2-4 independent sub-questions that together cover "
    "it. Each must be answerable on its own by a researcher with a search tool.",
    effort="medium",
    output_type=Plan,
    max_turns=2,
)
RESEARCHER = Agent(
    name="research_researcher",
    instructions="You are a meticulous researcher. Use the search tools, read the most relevant sources, and "
    "answer your sub-question in at most 150 words. Cite the documents you used as [doc-id].",
    tools=[_KB],
    server_tools=_server_tools(),
    effort="low",
    max_turns=6,
)
WRITER = Agent(
    name="research_writer",
    instructions="You write clear, well-structured research reports in Markdown: a title, a two-sentence "
    "summary, one section per finding, and a short conclusion. Keep citations. Under 600 words.",
    effort="medium",
    max_turns=2,
)
REVIEWER = Agent(
    name="research_reviewer",
    instructions="You review research reports. Accept the draft if it answers the question, is supported by "
    "the findings and cites sources; otherwise give specific, actionable feedback.",
    effort="medium",
    output_type=Verdict,
    max_turns=2,
)


class ResearchState(BaseModel):
    question: str
    max_revisions: int = 2
    require_approval: bool = True
    subquestions: list[dict[str, Any]] = Field(default_factory=list)
    findings: Annotated[list[dict[str, Any]], append] = Field(default_factory=list)
    draft: str | None = None
    feedback: Annotated[list[str], append] = Field(default_factory=list)
    revisions: int = 0
    accepted: bool = False
    approved: bool | None = None
    published_to: str | None = None


async def plan(state: ResearchState, ctx: NodeContext) -> dict[str, Any]:
    res = await run_agent(ctx, PLANNER, [{"role": "user", "content": state.question}])
    subtasks = (res.output or {}).get("subtasks") or [{"id": "q1", "instructions": state.question}]
    await ctx.emit("plan", {"subquestions": [t["instructions"] for t in subtasks]})
    return {"subquestions": subtasks[:4]}


def fan_out(state: ResearchState) -> list[Send]:
    return [
        Send("research", {"id": t["id"], "question": t["instructions"], "topic": state.question})
        for t in state.subquestions
    ]


async def research(arg: dict[str, Any], ctx: NodeContext) -> dict[str, Any]:
    prompt = f"Overall topic: {arg['topic']}\n\nYour sub-question: {arg['question']}"
    res = await run_agent(ctx, RESEARCHER, [{"role": "user", "content": prompt}])
    return {"findings": [{"id": arg["id"], "question": arg["question"], "answer": res.text}]}


async def write(state: ResearchState, ctx: NodeContext) -> dict[str, Any]:
    notes = "\n\n".join(f"### {f['question']}\n{f['answer']}" for f in sorted(state.findings, key=lambda f: f["id"]))
    prompt = f"Question: {state.question}\n\nFindings:\n{notes}"
    if state.draft and state.feedback:
        prompt += f"\n\nPrevious draft:\n{state.draft}\n\nFeedback to address:\n{state.feedback[-1]}"
    res = await run_agent(ctx, WRITER, [{"role": "user", "content": prompt}])
    return {"draft": res.text, "revisions": state.revisions + (1 if state.draft else 0)}


async def review(state: ResearchState, ctx: NodeContext) -> dict[str, Any]:
    res = await run_agent(
        ctx, REVIEWER, [{"role": "user", "content": f"Question: {state.question}\n\nDraft:\n{state.draft}"}]
    )
    verdict = res.output or {"accept": True, "feedback": ""}
    return {"accepted": bool(verdict["accept"]), "feedback": [verdict.get("feedback") or ""]}


def after_review(state: ResearchState) -> str:
    if not state.accepted and state.revisions < state.max_revisions:
        return "write"
    return "approve" if state.require_approval else "publish"


async def approve(state: ResearchState, ctx: NodeContext) -> dict[str, Any]:
    decision = await ctx.interrupt(
        {
            "type": "publish_approval",
            "question": state.question,
            "draft": state.draft,
            "help": 'Resume with {"approved": true} or {"approved": false, "feedback": "..."}',
        },
        kind="approval",
    )
    ok = bool(decision.get("approved")) if isinstance(decision, dict) else bool(decision)
    update: dict[str, Any] = {"approved": ok}
    if not ok and isinstance(decision, dict) and decision.get("feedback"):
        update["feedback"] = [str(decision["feedback"])]
        update["accepted"] = False
    return update


def after_approval(state: ResearchState) -> str:
    if state.approved:
        return "publish"
    return "write" if state.feedback and state.revisions < state.max_revisions + 1 else END


async def publish(state: ResearchState, ctx: NodeContext) -> dict[str, Any]:
    out_dir = Path(os.environ.get("CONDUCTOR_DATA_DIR", "data")) / "reports"

    def write_file(path: str, text: str) -> str:  # idempotent: same path for the same run
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return str(p)

    path = await ctx.activity("publish_report", write_file, str(out_dir / f"{ctx.run_id}.md"), state.draft or "")
    return {"published_to": path}


def workflows() -> list[Workflow]:
    g = Graph(
        ResearchState,
        name="research_report",
        version="1",
        description="Plan, research in parallel with MCP tools, write, review, get human sign-off, publish.",
    )
    g.add_node("plan", plan)
    g.add_node("research", research)
    g.add_node("write", write)
    g.add_node("review", review)
    g.add_node("approve", approve)
    g.add_node("publish", publish)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", fan_out)
    g.add_edge("research", "write")
    g.add_edge("write", "review")
    g.add_conditional_edges("review", after_review, ["write", "approve", "publish"])
    g.add_conditional_edges("approve", after_approval, {"publish": "publish", "write": "write", END: END})
    g.add_edge("publish", END)
    return [
        g.compile(
            a2a=True,
            tags=["research", "parallel", "mcp", "human-in-the-loop"],
            output=lambda st: {
                "report": st.draft,
                "approved": st.approved,
                "revisions": st.revisions,
                "published_to": st.published_to,
                "sources": len(st.findings),
            },
            examples=[{"question": "How do durable execution engines make AI agents reliable?"}],
        )
    ]


# --------------------------------------------------------------------------- offline scripted policies
def _planner(req: LLMRequest) -> Any:
    q = s.first_user_text(req).strip().rstrip("?")
    return {
        "subtasks": [
            {"id": "q1", "instructions": f"What are the core ideas behind: {q}?"},
            {"id": "q2", "instructions": f"What failure modes and trade-offs matter for: {q}?"},
            {"id": "q3", "instructions": f"What practical patterns apply to: {q}?"},
        ]
    }


def _researcher(req: LLMRequest) -> Any:
    names = s.tool_names(req)
    search = next((n for n in names if n.endswith("search_docs")), None)
    if search and search not in s.called_tools(req):
        topic = s.first_user_text(req).split("sub-question:")[-1]
        words = [w for w in re.findall(r"[A-Za-z]+", topic) if len(w) > 4][:6]
        return s.tool_call(search, {"query": " ".join(words) or "durable execution", "limit": 2})
    hits = s.parse_json_result(next((r["content"] for r in s.all_tool_results(req)), "[]"))
    items = hits.get("result", hits) if isinstance(hits, dict) else hits
    if isinstance(items, list) and items:
        return " ".join(f"{h.get('snippet', '')} [{h.get('id')}]" for h in items if isinstance(h, dict))
    return "No sources found in the knowledge base."


def _writer(req: LLMRequest) -> Any:
    text = s.first_user_text(req)
    question = text.split("\n", 1)[0].removeprefix("Question: ")
    findings = re.findall(r"### (.+)\n(.+)", text)
    body = "\n\n".join(f"## {q}\n{a}" for q, a in findings)
    return f"# {question}\n\nThis report summarises {len(findings)} findings.\n\n{body}\n\n## Conclusion\nSee above."


def _reviewer(req: LLMRequest) -> Any:
    draft = s.first_user_text(req)
    ok = "## Conclusion" in draft and "[" in draft
    return {"accept": ok, "feedback": "" if ok else "Add a conclusion and cite the sources."}


def scripted_policies() -> dict[str, Any]:
    return {
        "research_planner": _planner,
        "research_researcher": _researcher,
        "research_writer": _writer,
        "research_reviewer": _reviewer,
    }
