"""FastAPI service: the agent, the index and the models live here.

`POST /chat` streams the graph node by node over SSE so the UI can show progress
without importing the graph. Node updates are rendered to strings here rather than
shipped as raw state: the UI stays free of any knowledge of the state shape, and
nothing has to be JSON-serializable that isn't already.
"""

import json

from fastapi import FastAPI
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from arag.config import settings

app = FastAPI(title="10-K Analyst API")

STEP_LABELS = {
    "router": "routing",
    "read_image": "reading image",
    "planner": "planning",
    "execute_step": "executing",
    "dispatcher": "scheduling",
    "validator": "validating",
    "synthesizer": "writing answer",
    "direct": "answering",
}


def describe(node: str, data: dict) -> str | None:
    if node == "router":
        return f"**route** → {data.get('route')}"
    if node == "planner":
        steps = "\n".join(
            f"  {i}. `{s.get('action', 'retrieve')}` {s['query']}"
            for i, s in enumerate(data.get("plan", []), 1)
        )
        return f"**plan**\n{steps}"
    if node == "execute_step":
        r = data["step_results"][0]
        head = f"**{r['action']}** “{r['query'][:70]}”"
        if r["action"] == "calculate":
            if r["sufficient"] and r["docs"]:
                return f"{head}\n  → `{r['docs'][0]['text']}`"
            return f"{head}\n  → failed: {r.get('error', 'no operands extracted')}"
        lines = [f"{head} → {len(r['docs'])} docs, sufficient={r['sufficient']}"]
        if (used := r.get("query_used")) and used != r["query"]:
            lines.append(f"  rewritten → “{used[:70]}”")
        if srcs := ", ".join(
            f"{d['ticker']} FY{d['fiscal_year']} {d['section']}" for d in r["docs"][:4]
        ):
            lines.append(f"  sources: {srcs}")
        return "\n".join(lines)
    if node == "read_image":
        return "**image** → extracted content added to evidence"
    if node == "validator":
        return "**validator** → " + ("retrying" if data else "ok")
    return None


class ChatRequest(BaseModel):
    question: str
    thread_id: str = "default"
    image: str | None = None  # base64 png/jpeg


@app.get("/health")
def health() -> dict:
    from arag.preflight import health as check

    problem = check()
    return {
        "status": "ok" if problem is None else "degraded",
        "problem": problem,
        "model": settings.llm_model,
        "embedding_model": settings.embedding_model,
    }


@app.get("/corpus")
def corpus() -> dict:
    from arag.retrieval import corpus_summary

    try:
        return {"filings": corpus_summary().split("; ")}
    except Exception as exc:
        return {"filings": [], "error": f"{type(exc).__name__}: {exc}"}


@app.post("/chat")
def chat(req: ChatRequest) -> EventSourceResponse:
    from arag.graph import agent_graph, prepare_turn

    def events():
        turn, config = prepare_turn(req.question, req.image, req.thread_id)
        try:
            for update in agent_graph.stream(turn, config, stream_mode="updates"):
                for node, data in update.items():
                    yield {
                        "event": "node",
                        "data": json.dumps(
                            {
                                "label": STEP_LABELS.get(node, node),
                                "line": describe(node, data or {}),
                            }
                        ),
                    }
            answer = agent_graph.get_state(config).values["final_answer"]
            yield {"event": "answer", "data": json.dumps({"answer": answer})}
        except Exception as exc:
            from arag.preflight import health as check

            detail = check() or f"**{type(exc).__name__}** — {exc}"
            yield {"event": "error", "data": json.dumps({"error": detail})}

    return EventSourceResponse(events())
