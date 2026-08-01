"""Main agent graph.

router -> direct
       -> planner -> execute_step (parallel via Send) -> validator -> synthesizer
                            ^\_________________________________/
                              remedial step (Command): retry or web fallback
"""

import operator
from typing import Annotated, Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.types import Command, Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from arag.config import settings
from arag.llm import llm
from arag.rag import run_rag
from arag.retrieval import corpus_summary
from arag.web import web_search


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    route: str
    plan: list[dict[str, Any]]
    step_results: Annotated[list[dict[str, Any]], operator.add]
    retry_count: int
    final_answer: str


class Route(BaseModel):
    route: Literal["direct", "research"] = Field(
        description="'research' if answering needs facts from the SEC 10-K filings, else 'direct'"
    )


class Step(BaseModel):
    query: str = Field(description="self-contained search query for one fact")
    ticker: str | None = Field(default=None, description="filter: ticker, only if identifiable")
    fiscal_year: int | None = Field(
        default=None, description="filter: a fiscal year listed in the knowledge base"
    )


class Plan(BaseModel):
    steps: list[Step]


class Verdict(BaseModel):
    verdict: Literal["ok", "bad", "gap"] = Field(
        description="ok: evidence answers the question. bad: evidence off-target, retry "
        "retrieval. gap: the reports genuinely lack this, needs web search."
    )
    missing: str | None = Field(
        default=None, description="for bad/gap: a search query for what is missing"
    )


ROUTER_PROMPT = """Classify the user message.

'research': asks for facts, figures or content from the financial
reports in the knowledge base ({corpus}).
'direct': greetings, questions about this assistant, or anything
answerable without the reports.

Message: {question}"""

DIRECT_PROMPT = """You are a financial-report assistant. Your knowledge
base contains these reports: {corpus}. Answer briefly. If asked what
you can do: you answer questions about these reports and back every
figure with a citation.

Message: {question}"""

PLAN_PROMPT = """Break the question into retrieval steps for searching
financial reports. Knowledge base: {corpus}.

Rules: one step per single fact needed. A simple question is exactly
one step. Comparisons need one step per company and per year. Each
query must be self-contained (name the company and metric). Set ticker
and fiscal_year filters only with values from the knowledge base list;
omit them if unsure. At most {max_steps} steps.

Question: {question}"""

VALIDATOR_PROMPT = """Judge whether the evidence can answer the question.

'ok': it can. 'bad': the answer should be in the reports but retrieval
came back off-target — give a better retrieval query in 'missing'.
'gap': the reports cannot contain this — give a web search query in
'missing'. The knowledge base holds ONLY these reports: {corpus}.
Questions about any other company, or about events after these fiscal
years, are always 'gap'.

Question: {question}

Evidence summary:
{summary}"""

SYNTH_PROMPT = """Answer the question using ONLY the evidence below.
Cite every figure: [TICKER FY2026 Item 7] for report evidence, [WEB url]
for web evidence — and mark web-sourced facts as external, unverified
against the filings. Amounts are in millions of USD unless stated
otherwise. If the evidence is insufficient, say so plainly — never
guess numbers.

Question: {question}

Evidence:
{evidence}"""


def _question(state: AgentState) -> str:
    return state["messages"][-1].content


def router(state: AgentState) -> dict:
    prompt = ROUTER_PROMPT.format(corpus=corpus_summary(), question=_question(state))
    verdict = llm().with_structured_output(Route).invoke(prompt)
    return {"route": verdict.route}


def direct_answer(state: AgentState) -> dict:
    prompt = DIRECT_PROMPT.format(corpus=corpus_summary(), question=_question(state))
    reply = llm().invoke(prompt)
    return {"messages": [reply], "final_answer": reply.content}


def planner(state: AgentState) -> dict:
    prompt = PLAN_PROMPT.format(
        corpus=corpus_summary(), max_steps=settings.max_subtasks, question=_question(state)
    )
    plan = llm().with_structured_output(Plan).invoke(prompt)
    steps = [s.model_dump() for s in plan.steps[: settings.max_subtasks]]
    return {"plan": steps or [{"query": _question(state), "ticker": None, "fiscal_year": None}]}


def execute_step(payload: dict) -> dict:
    """Executes one plan step — the only place tools run. Spawned in parallel via Send."""
    step = payload["step"]
    if step.get("action") == "web_search":
        result = {
            "action": "web_search",
            "query": step["query"],
            "query_used": step["query"],
            "docs": web_search(step["query"]),
            "sufficient": True,
        }
    else:
        filters = {k: step[k] for k in ("ticker", "fiscal_year") if step.get(k)}
        rag = run_rag(step["query"], filters or None)
        result = {
            "action": "retrieve",
            "query": step["query"],
            "query_used": rag["query_used"],
            "docs": rag["docs"],
            "sufficient": rag["sufficient"],
        }
    return {"step_results": [result]}


def fan_out(state: AgentState) -> list[Send]:
    return [Send("execute_step", {"step": s}) for s in state["plan"]]


def validator(state: AgentState) -> Command[Literal["synthesizer", "execute_step"]]:
    summary = "\n".join(
        f"- [{r['action']}] {r['query']} -> sufficient={r['sufficient']}, "
        + "; ".join(" ".join(d["text"].split())[:200] for d in r["docs"][:2])
        for r in state["step_results"]
    )
    prompt = VALIDATOR_PROMPT.format(
        corpus=corpus_summary(), question=_question(state), summary=summary
    )
    verdict = llm().with_structured_output(Verdict).invoke(prompt)
    if verdict.verdict == "ok" or state["retry_count"] >= settings.max_replans:
        return Command(goto="synthesizer")
    action = "web_search" if verdict.verdict == "gap" else "retrieve"
    step = {"action": action, "query": verdict.missing or _question(state)}
    return Command(
        update={"retry_count": state["retry_count"] + 1, "plan": state["plan"] + [step]},
        goto=[Send("execute_step", {"step": step})],
    )


def _cite(d: dict) -> str:
    if d.get("kind") == "web":
        return f"[WEB {d['url']}] {d['title']}: {d['text']}"
    return f"[{d['ticker']} FY{d['fiscal_year']} {d['section']}] {d['text']}"


def synthesizer(state: AgentState) -> dict:
    if not any(r["docs"] for r in state["step_results"]):
        text = (
            "I could not find evidence for this in the knowledge base "
            f"({corpus_summary()}) or on the web, so I cannot answer it reliably."
        )
        return {"messages": [AIMessage(content=text)], "final_answer": text}
    seen: set[str] = set()
    blocks = []
    for r in state["step_results"]:
        chunks = []
        for d in r["docs"]:
            key = d["text"][:80]
            if key not in seen:
                seen.add(key)
                chunks.append(_cite(d))
        status = "" if r["sufficient"] else " (retrieval found no sufficient evidence)"
        blocks.append(f"Sub-question: {r['query']}{status}\n" + "\n".join(chunks))
    evidence = "\n\n".join(blocks) or "(none)"
    prompt = SYNTH_PROMPT.format(question=_question(state), evidence=evidence)
    reply = llm().invoke(prompt)
    return {"messages": [reply], "final_answer": reply.content}


def after_router(state: AgentState) -> str:
    return state["route"]


agent_graph = (
    StateGraph(AgentState)
    .add_node("router", router)
    .add_node("direct", direct_answer)
    .add_node("planner", planner)
    .add_node("execute_step", execute_step)
    .add_node("validator", validator)
    .add_node("synthesizer", synthesizer)
    .add_edge(START, "router")
    .add_conditional_edges("router", after_router, {"direct": "direct", "research": "planner"})
    .add_conditional_edges("planner", fan_out, ["execute_step"])
    .add_edge("execute_step", "validator")
    .add_edge("direct", END)
    .add_edge("synthesizer", END)
    .compile()
)


def run_agent(question: str) -> AgentState:
    initial: AgentState = {
        "messages": [HumanMessage(question)],
        "route": "",
        "plan": [],
        "step_results": [],
        "retry_count": 0,
        "final_answer": "",
    }
    return agent_graph.invoke(initial)
