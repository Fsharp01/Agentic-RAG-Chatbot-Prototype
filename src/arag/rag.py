"""RAG subgraph: retrieve -> grade -> (rewrite -> retrieve)*, bounded by max_rewrites.

Pure retrieval: no web fallback here. On failure it returns sufficient=False
and lets the caller (main graph's validator) decide what to do.
"""

from functools import lru_cache
from typing import Any, Literal

from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from arag.config import settings
from arag.retrieval import hybrid_search


class RagState(TypedDict):
    query: str  # the caller's question, never mutated
    query_used: str  # what we actually searched with (after rewrites)
    filters: dict[str, Any] | None
    docs: list[dict[str, Any]]
    sufficient: bool
    rewrites: int


class Grade(BaseModel):
    relevant: list[int] = Field(description="indices of documents that help answer the query")
    sufficient: bool = Field(description="whether the relevant documents suffice to answer")


class Rewritten(BaseModel):
    query: str = Field(description="improved search query")


GRADE_PROMPT = """You judge retrieved excerpts from SEC 10-K filings.

Query: {query}

Documents:
{docs}

Return the indices of documents relevant to the query, and whether they
are sufficient to answer it. Be strict: financial questions need the
actual figures, not just related prose."""

REWRITE_PROMPT = """A search over SEC 10-K filings failed to find sufficient results.

Query: {query}

Rewrite it as a better search query: expand financial jargon, name the
likely 10-K section wording (e.g. 'net sales', 'total revenue', 'risk
factors'), keep company names and years. Never invent years, companies
or facts absent from the query. Always output a search query, even for
unclear input — never ask for clarification."""


@lru_cache(maxsize=1)
def _llm() -> ChatOllama:
    # reasoning=False: gemma4 thinking mode costs ~5x latency on quick judgment calls
    return ChatOllama(
        model=settings.llm_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        reasoning=False,
        keep_alive="30m",
        num_predict=512,
    )


def retrieve(state: RagState) -> dict:
    query = state.get("query_used") or state["query"]
    return {"query_used": query, "docs": hybrid_search(query, state.get("filters"))}


def grade(state: RagState) -> dict:
    docs_block = "\n\n".join(
        f"[{i}] ({d['ticker']} FY{d['fiscal_year']} {d['section']}) {d['text'][:500]}"
        for i, d in enumerate(state["docs"])
    )
    prompt = GRADE_PROMPT.format(query=state["query"], docs=docs_block)
    verdict = _llm().with_structured_output(Grade).invoke(prompt)
    kept = [state["docs"][i] for i in verdict.relevant if i < len(state["docs"])]
    return {"docs": kept, "sufficient": verdict.sufficient and bool(kept)}


def rewrite(state: RagState) -> dict:
    prompt = REWRITE_PROMPT.format(query=state.get("query_used") or state["query"])
    result = _llm().with_structured_output(Rewritten).invoke(prompt)
    return {"query_used": result.query, "rewrites": state["rewrites"] + 1}


def after_grade(state: RagState) -> Literal["rewrite", "__end__"]:
    if state["sufficient"] or state["rewrites"] >= settings.max_rewrites:
        return END
    return "rewrite"


rag_graph = (
    StateGraph(RagState)
    .add_node("retrieve", retrieve)
    .add_node("grade", grade)
    .add_node("rewrite", rewrite)
    .add_edge(START, "retrieve")
    .add_edge("retrieve", "grade")
    .add_conditional_edges("grade", after_grade, ["rewrite", END])
    .add_edge("rewrite", "retrieve")
    .compile()
)


def run_rag(query: str, filters: dict[str, Any] | None = None) -> RagState:
    initial: RagState = {
        "query": query,
        "query_used": "",
        "filters": filters,
        "docs": [],
        "sufficient": False,
        "rewrites": 0,
    }
    return rag_graph.invoke(initial)
