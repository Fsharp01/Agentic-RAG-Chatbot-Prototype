"""Main agent graph.

Step 3 skeleton: router -> direct | research -> synthesizer.
The research node is a placeholder single RAG call; the planner/executor
fan-out replaces it next.
"""

import operator
from typing import Annotated, Any, Literal

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph, add_messages
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from arag.llm import llm
from arag.rag import run_rag
from arag.retrieval import corpus_summary


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    route: str
    step_results: Annotated[list[dict[str, Any]], operator.add]
    final_answer: str


class Route(BaseModel):
    route: Literal["direct", "research"] = Field(
        description="'research' if answering needs facts from the SEC 10-K filings, else 'direct'"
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


def research(state: AgentState) -> dict:
    rag = run_rag(_question(state))
    result = {
        "action": "retrieve",
        "query_used": rag["query_used"],
        "docs": rag["docs"],
        "sufficient": rag["sufficient"],
    }
    return {"step_results": [result]}


def synthesizer(state: AgentState) -> dict:
    evidence = "\n\n".join(
        f"[{d['ticker']} FY{d['fiscal_year']} {d['section']}] {d['text']}"
        for r in state["step_results"]
        for d in r["docs"]
    )
    prompt = SYNTH_PROMPT.format(question=_question(state), evidence=evidence or "(none)")
    reply = llm().invoke(prompt)
    return {"messages": [reply], "final_answer": reply.content}


def after_router(state: AgentState) -> str:
    return state["route"]


agent_graph = (
    StateGraph(AgentState)
    .add_node("router", router)
    .add_node("direct", direct_answer)
    .add_node("research", research)
    .add_node("synthesizer", synthesizer)
    .add_edge(START, "router")
    .add_conditional_edges("router", after_router, {"direct": "direct", "research": "research"})
    .add_edge("research", "synthesizer")
    .add_edge("direct", END)
    .add_edge("synthesizer", END)
    .compile()
)


def run_agent(question: str) -> AgentState:
    initial: AgentState = {
        "messages": [HumanMessage(question)],
        "route": "",
        "step_results": [],
        "final_answer": "",
    }
    return agent_graph.invoke(initial)
