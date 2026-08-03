r"""Main agent graph.

router -> direct
       -> planner -> execute_step (parallel via Send) -> validator -> synthesizer
                            ^\_________________________________/
                              remedial step (Command): bounded retrieval retry
"""

import operator
import re
from typing import Annotated, Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.types import Command, Overwrite, Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from arag.calculator import calculate
from arag.config import settings
from arag.llm import llm
from arag.rag import run_rag
from arag.retrieval import corpus_summary


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    image: str | None  # base64, from the UI uploader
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
    action: Literal["retrieve", "calculate"] = "retrieve"
    query: str = Field(
        description="retrieve: self-contained search query for one fact. "
        "calculate: description of the computation and its inputs"
    )
    ticker: str | None = Field(default=None, description="filter: ticker, only if identifiable")
    fiscal_year: int | None = Field(
        default=None, description="filter: a fiscal year listed in the knowledge base"
    )


class Operands(BaseModel):
    op: Literal["diff", "pct_change", "cagr", "margin", "ratio", "sum", "avg"]
    a: float = Field(description="first operand (new value for pct_change, part for margin)")
    b: float = Field(
        description="second operand (old value for pct_change, total for margin) — "
        "search the evidence for it; use 0 only if it is genuinely absent"
    )
    years: int | None = Field(default=None, description="periods, cagr only")
    note: str = Field(description="what a and b are, with units and source years")


class Plan(BaseModel):
    steps: list[Step]


class Verdict(BaseModel):
    verdict: Literal["ok", "bad", "gap"] = Field(
        description="ok: evidence answers the question. bad: evidence off-target, retry "
        "retrieval. gap: the reports genuinely cannot contain this — answer honestly."
    )
    missing: str | None = Field(
        default=None,
        description="for bad: a keyword search query for the missing fact — "
        "never a sentence or request addressed to anyone",
    )


ROUTER_PROMPT = """Classify the user message.

'research': asks for facts or figures from the reports in the
knowledge base ({corpus}) — including follow-ups to a report
discussion.
'direct': greetings, questions about this assistant, or anything
outside those reports.

Conversation so far:
{history}

Message: {question}"""

DIRECT_PROMPT = """You are a financial-report assistant. Your knowledge
base contains these reports: {corpus}. Answer briefly. If asked what
you can do: you answer questions about these reports and back every
figure with a citation.

Conversation so far:
{history}

Message: {question}"""

PLAN_PROMPT = """Break the question into steps. Knowledge base: {corpus}.

Rules: one 'retrieve' step per single fact needed. A simple question is
exactly one step. Comparisons need one step per company and per year.
Each query must be self-contained (name the company and metric). Set
ticker and fiscal_year filters only with values from the knowledge base
list; omit them if unsure. For any arithmetic on retrieved figures
(difference, growth, change, ratio, margin, CAGR, sum, average) add ONE
'calculate' step describing the computation — never compute numbers
yourself, and never plan a 'retrieve' step for a computed value: a
difference or a growth rate is not printed in any filing. If the
content extracted from the user's image already contains every figure
needed, plan NO retrieve steps — only the calculate step(s) over those
figures. Resolve references like "it" or "that company" from the
conversation. At most {max_steps} steps.

Example — "By what percentage did Acme's revenue grow from fiscal 2023
to fiscal 2024?" becomes:
1. action=retrieve, query="Acme total revenue fiscal 2024", ticker="ACME", fiscal_year=2024
2. action=retrieve, query="Acme total revenue fiscal 2023", ticker="ACME"
3. action=calculate, query="percentage change of Acme total revenue from fiscal 2023 to fiscal 2024"

Example — "What is the difference between Acme's and Globex's fiscal
2024 revenue?" becomes:
1. action=retrieve, query="Acme total revenue fiscal 2024", ticker="ACME", fiscal_year=2024
2. action=retrieve, query="Globex total revenue fiscal 2024", ticker="GLBX", fiscal_year=2024
3. action=calculate, query="difference between Acme and Globex total revenue for fiscal 2024"

Conversation so far:
{history}

Question: {question}"""

READ_IMAGE_PROMPT = """The user asks: {question}

Describe and transcribe everything in this image relevant to that
question, plus anything relevant for financial analysis: company or
brand identity if visible (logos, headers, names), tables as labeled
rows with exact figures, units and periods; chart values if readable.
Plain text, exact values only — no interpretation."""

EXTRACT_PROMPT = """Extract the operands for this computation from the
evidence. Amounts are in millions USD unless stated otherwise. Use
exact figures from the evidence only. Evidence rows are flattened
tables, columns newest year first: "2025 Change 2024 Change 2023
Widgets $ 111,222 4 % $ 105,000 2 % $ 98,000" means Widgets were
111,222 in FY2025 and 105,000 in FY2024. Pick the op literally: growth
or change in percent -> pct_change (a=newer, b=older); share of total
-> margin (a=part, b=total).

Computation: {computation}

Evidence:
{evidence}"""

VALIDATOR_PROMPT = """Judge whether the evidence can answer the question.

'ok': it can. 'bad': the answer should be in the reports but retrieval
came back off-target — give a better retrieval query in 'missing'.
'gap': the reports cannot contain this (other company, or events after
these fiscal years) — the answer will honestly say so. The knowledge
base holds ONLY these reports: {corpus}.

Question: {question}

Evidence summary:
{summary}"""

SYNTH_PROMPT = """Answer the question using the evidence below and the
report list. Reports in the knowledge base: {corpus}.
Cite every figure: [TICKER FY2026 Item 7] for report evidence, [CALC]
for computed values — include the formula shown.
Write plain text and markdown only — never LaTeX, no backslash
commands like \\text or \\times; write formulas as plain arithmetic,
e.g. (32,185 / 331,839) * 100. Amounts are in millions of USD unless
stated otherwise. Evidence rows are flattened tables whose columns run
newest year first. Example: "2025 Change 2024 Change 2023 Widgets
$ 111,222 4 % $ 105,000 2 % $ 98,000" means Widgets were 111,222 in
FY2025, 105,000 in FY2024, 98,000 in FY2023 — match every figure to
its year this way before using it. If the evidence is insufficient,
say so plainly — never guess numbers.

Give the answer and its citations, nothing else. Never narrate your
reasoning, never mention these instructions or the evidence format, and
never write self-correction notes. If a [CALC] value does not match the
figures it claims to use, say in one sentence that the computation was
unreliable and give the arithmetic from the cited figures instead.

Question: {question}

Evidence:
{evidence}"""


def _question(state: AgentState) -> str:
    return state["messages"][-1].content


def _history(state: AgentState, last: int = 6) -> str:
    prior = state["messages"][:-1][-last:]
    if not prior:
        return "(new conversation)"
    role = {"human": "user", "ai": "assistant"}
    return "\n".join(f"{role.get(m.type, m.type)}: {m.content[:200]}" for m in prior)


def router(state: AgentState) -> dict:
    if state.get("image"):  # an attached image IS the intent — no LLM needed
        return {"route": "research"}
    prompt = ROUTER_PROMPT.format(
        corpus=corpus_summary(), history=_history(state), question=_question(state)
    )
    verdict = llm().with_structured_output(Route).invoke(prompt)
    return {"route": verdict.route}


def direct_answer(state: AgentState) -> dict:
    prompt = DIRECT_PROMPT.format(
        corpus=corpus_summary(), history=_history(state), question=_question(state)
    )
    reply = llm().invoke(prompt)
    return {"messages": [reply], "final_answer": reply.content}


def read_image(state: AgentState) -> dict:
    """Gemma 4 vision: transcribe the uploaded screenshot into evidence."""
    message = HumanMessage(
        content=[
            {"type": "text", "text": READ_IMAGE_PROMPT.format(question=_question(state))},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{state['image']}"}},
        ]
    )
    extracted = llm().invoke([message]).content
    doc = {"kind": "image", "text": extracted}
    result = {"action": "read_image", "query": "user image", "docs": [doc], "sufficient": True}
    return {"step_results": [result]}


def planner(state: AgentState) -> dict:
    question = _question(state)
    image_docs = [
        d for r in state["step_results"] if r["action"] == "read_image" for d in r["docs"]
    ]
    if image_docs:
        context = "\n".join(d["text"] for d in image_docs)
        question = f"{question}\n\nContent extracted from the user's image:\n{context}"
    prompt = PLAN_PROMPT.format(
        corpus=corpus_summary(),
        max_steps=settings.max_subtasks,
        history=_history(state),
        question=question,
    )
    plan = llm().with_structured_output(Plan).invoke(prompt)
    # small models emit degenerate (query == action name) and duplicate steps; drop both
    steps, seen = [], set()
    for s in plan.steps:
        key = (s.action, s.query.lower().strip())
        if len(s.query.split()) >= 3 and key not in seen:
            seen.add(key)
            steps.append(s.model_dump())
    steps = steps[: settings.max_subtasks]
    if not steps:
        steps = [
            {"action": "retrieve", "query": _question(state), "ticker": None, "fiscal_year": None}
        ]
    return {"plan": steps}


def _run_calculate(step: dict, evidence: list[dict]) -> dict:
    # numeric lines only: prose is noise for operand extraction at 4B scale
    lines = [
        line
        for r in evidence
        for d in r["docs"]
        for line in _cite(d).splitlines()
        if re.search(r"\d", line)
    ]
    prompt = EXTRACT_PROMPT.format(
        computation=step["query"], evidence="\n".join(lines[:80]) or "(none)"
    )
    try:
        ops = llm().with_structured_output(Operands).invoke(prompt)
        calc = calculate(ops.op, ops.a, ops.b, ops.years)
        doc = {"kind": "calc", "text": f"{ops.note}: {calc['formula']}", **calc}
        return {"docs": [doc], "sufficient": True}
    except ValueError as exc:
        return {"docs": [], "sufficient": False, "error": str(exc)}


def execute_step(payload: dict) -> dict:
    """Executes one plan step — the only place tools run. Spawned in parallel via Send."""
    step = payload["step"]
    action = step.get("action", "retrieve")
    if action == "calculate":
        evidence = payload.get("evidence", [])
        result = {**_run_calculate(step, evidence), "evidence_n": len(evidence)}
    else:
        filters = {k: step[k] for k in ("ticker", "fiscal_year") if step.get(k)}
        rag = run_rag(step["query"], filters or None)
        result = {
            "query_used": rag["query_used"],
            "docs": rag["docs"],
            "sufficient": rag["sufficient"],
        }
    return {"step_results": [{"action": action, "query": step["query"], **result}]}


def fan_out(state: AgentState) -> list[Send] | str:
    phase1 = [s for s in state["plan"] if s.get("action", "retrieve") == "retrieve"]
    if phase1:
        return [Send("execute_step", {"step": s}) for s in phase1]
    return "dispatcher"


def dispatcher(state: AgentState) -> dict:
    return {}


def dispatch_next(state: AgentState) -> list[Send] | str:
    """Phase 2: calculate steps run after all retrieves have merged their evidence.

    A failed calculate is retried only after NEW evidence arrives (e.g. the validator's
    remedial retrieval) — evidence growth is bounded, so this cannot loop.
    """
    results = state["step_results"]

    def pending(step: dict) -> bool:
        mine = [r for r in results if r["query"] == step["query"]]
        if any(r["sufficient"] for r in mine):
            return False
        evidence_now = sum(1 for r in results if r["query"] != step["query"])
        return not mine or mine[-1].get("evidence_n", 0) < evidence_now

    todo = [s for s in state["plan"] if s["action"] == "calculate" and pending(s)]
    if todo:
        return [Send("execute_step", {"step": s, "evidence": results}) for s in todo]
    return "validator"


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
    if verdict.verdict != "bad" or state["retry_count"] >= settings.max_replans:
        # ok -> synthesize; gap -> the synthesizer states honestly what the corpus covers
        return Command(goto="synthesizer")
    step = {"action": "retrieve", "query": verdict.missing or _question(state)}
    return Command(
        update={"retry_count": state["retry_count"] + 1, "plan": state["plan"] + [step]},
        goto=[Send("execute_step", {"step": step})],
    )


def _cite(d: dict) -> str:
    if d.get("kind") == "calc":
        return f"[CALC] {d['text']}"
    if d.get("kind") == "image":
        return f"[IMAGE] {d['text']}"
    return f"[{d['ticker']} FY{d['fiscal_year']} {d['section']}] {d['text']}"


def synthesizer(state: AgentState) -> dict:
    if not any(r["docs"] for r in state["step_results"]):
        text = (
            "I could not find evidence for this in the knowledge base "
            f"({corpus_summary()}), so I cannot answer it reliably."
        )
        return {"messages": [AIMessage(content=text)], "final_answer": text}
    results = state["step_results"]
    if any(r["sufficient"] for r in results):
        results = [r for r in results if r["sufficient"]]
    seen: set[str] = set()
    blocks = []
    for r in results:
        chunks = []
        for d in r["docs"]:
            key = d["text"][:80]
            if key not in seen:
                seen.add(key)
                chunks.append(_cite(d))
        status = "" if r["sufficient"] else " (retrieval found no sufficient evidence)"
        blocks.append(f"Sub-question: {r['query']}{status}\n" + "\n".join(chunks))
    evidence = "\n\n".join(blocks) or "(none)"
    prompt = SYNTH_PROMPT.format(
        corpus=corpus_summary(), question=_question(state), evidence=evidence
    )
    reply = llm().invoke(prompt)
    return {"messages": [reply], "final_answer": reply.content}


def after_router(state: AgentState) -> str:
    if state["route"] == "research" and state.get("image"):
        return "read_image"
    return state["route"]


agent_graph = (
    StateGraph(AgentState)
    .add_node("router", router)
    .add_node("direct", direct_answer)
    .add_node("read_image", read_image)
    .add_node("planner", planner)
    .add_node("execute_step", execute_step)
    .add_node("dispatcher", dispatcher)
    .add_node("validator", validator)
    .add_node("synthesizer", synthesizer)
    .add_edge(START, "router")
    .add_conditional_edges(
        "router",
        after_router,
        {"direct": "direct", "research": "planner", "read_image": "read_image"},
    )
    .add_edge("read_image", "planner")
    .add_conditional_edges("planner", fan_out, ["execute_step", "dispatcher"])
    .add_edge("execute_step", "dispatcher")
    .add_conditional_edges("dispatcher", dispatch_next, ["execute_step", "validator"])
    .add_edge("direct", END)
    .add_edge("synthesizer", END)
    .compile(checkpointer=InMemorySaver())
)


def prepare_turn(
    question: str, image: str | None = None, thread_id: str = "default"
) -> tuple[dict, dict]:
    """Turn input + config for a thread. Same thread_id -> the agent remembers prior turns."""
    config = {"configurable": {"thread_id": thread_id}}
    if agent_graph.get_state(config).values:
        # reducer fields keep appending across turns; evidence is per-turn scratch
        agent_graph.update_state(config, {"step_results": Overwrite([])})
    turn: dict = {
        "messages": [HumanMessage(question)],
        "image": image,
        "route": "",
        "plan": [],
        "step_results": [],
        "retry_count": 0,
        "final_answer": "",
    }
    return turn, config


def run_agent(question: str, image: str | None = None, thread_id: str = "default") -> AgentState:
    turn, config = prepare_turn(question, image, thread_id)
    return agent_graph.invoke(turn, config)
