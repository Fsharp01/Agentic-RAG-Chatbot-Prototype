"""Main agent graph: router -> direct | planner -> parallel retrieval -> synthesizer."""

import operator
from typing import Annotated, Any, Literal

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from arag.config import settings
from arag.llm import llm
from arag.rag import run_rag
from arag.retrieval import corpus_summary


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    route: str
    plan: list[dict[str, Any]]
    step_results: Annotated[list[dict[str, Any]], operator.add]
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

SYNTH_PROMPT = """Answer the question using ONLY the evidence below.
Cite every figure like [TICKER FY2026 Item 7]. Amounts are in millions
of USD unless stated otherwise. If the evidence is insufficient, say so
plainly — never guess numbers.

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


def retrieval_worker(payload: dict) -> dict:
    """Runs one plan step through the RAG subgraph. Spawned in parallel via Send."""
    step = payload["step"]
    filters = {k: step[k] for k in ("ticker", "fiscal_year") if step.get(k)}
    rag = run_rag(step["query"], filters or None)
    result = {
        "query": step["query"],
        "query_used": rag["query_used"],
        "docs": rag["docs"],
        "sufficient": rag["sufficient"],
    }
    return {"step_results": [result]}


def fan_out(state: AgentState) -> list[Send]:
    return [Send("retrieval_worker", {"step": s}) for s in state["plan"]]


def synthesizer(state: AgentState) -> dict:
    seen: set[str] = set()
    blocks = []
    for r in state["step_results"]:
        chunks = []
        for d in r["docs"]:
            key = f"{d['ticker']}:{d['fiscal_year']}:{d['text'][:80]}"
            if key not in seen:
                seen.add(key)
                chunks.append(f"[{d['ticker']} FY{d['fiscal_year']} {d['section']}] {d['text']}")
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
    .add_node("retrieval_worker", retrieval_worker)
    .add_node("synthesizer", synthesizer)
    .add_edge(START, "router")
    .add_conditional_edges("router", after_router, {"direct": "direct", "research": "planner"})
    .add_conditional_edges("planner", fan_out, ["retrieval_worker"])
    .add_edge("retrieval_worker", "synthesizer")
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
        "final_answer": "",
    }
    return agent_graph.invoke(initial)
