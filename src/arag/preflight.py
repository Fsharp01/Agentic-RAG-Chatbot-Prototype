"""Startup checks: Ollama reachable, LLM pulled, embedder baked, index readable.

Runs as its own process before Streamlit (Dockerfile CMD). The LLM is the one piece the
image cannot bake in — it lives in the ollama volume — so a fresh clone starts without it;
reporting that here makes it a line in `docker compose logs`, not a traceback on the first
question. Never exits non-zero: the UI comes up regardless and repeats the diagnosis.
"""

import os
import sys
import time

import ollama

from arag.config import settings

W = 58  # box width


def say(line: str = "") -> None:
    print(line, flush=True)  # docker logs must show progress live


def step(n: int, total: int, label: str, outcome: str) -> None:
    say(f"[{n}/{total}] {label:.<34} {outcome}")


def box(title: str, lines: list[str]) -> None:
    say()
    say(f"  +-- {title} " + "-" * max(0, W - len(title) - 6))
    for line in lines:
        say(f"  | {line}")
    say("  +" + "-" * (W - 2))
    say()


def wait_for_ollama(client: ollama.Client) -> bool:
    """Poll until the server answers: a slow-starting sidecar is not a failure."""
    deadline = time.monotonic() + settings.preflight_timeout_s
    waited = False
    while time.monotonic() < deadline:
        try:
            client.list()
            if waited:
                say()
            return True
        except Exception:
            if not waited:
                say(f"        waiting for ollama at {settings.ollama_base_url} ...")
                waited = True
            time.sleep(2)
    return False


def find_model(client: ollama.Client) -> tuple[bool, float, list[str]]:
    """Return (present, size_bytes, available). Bare names resolve to their :latest tag."""
    models = client.list().models
    names = [m.model for m in models]
    wanted = settings.llm_model
    candidates = {wanted, wanted if ":" in wanted else f"{wanted}:latest"}
    for m in models:
        if m.model in candidates:
            return True, float(m.size or 0), names
    return False, 0.0, names


def health() -> str | None:
    """One-line problem description for the UI to show, or None when serving is possible."""
    try:
        present, _, available = find_model(ollama.Client(host=settings.ollama_base_url))
    except Exception:
        return (
            f"**Cannot reach Ollama** at `{settings.ollama_base_url}`. "
            "Start it (`docker compose ps`) or point `ARAG_OLLAMA_BASE_URL` at it."
        )
    if not present:
        return (
            f"**The model `{settings.llm_model}` is not downloaded yet** — questions will fail. "
            f"Run once (~10 GB): `docker compose exec ollama ollama pull {settings.llm_model}` "
            f"(installed now: {', '.join(available) if available else 'nothing'})."
        )
    from arag.retrieval import embedder_path

    try:
        embedder_path()
    except Exception:
        return (
            f"**The embedding model `{settings.embedding_model}` is not downloaded** — "
            "retrieval will fail. It is fetched at startup and needs internet the first "
            "time; restart the container (`make logs` shows the download)."
        )
    return None


def size(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def pull(client: ollama.Client, model: str) -> bool:
    """Stream a pull, logging every 10% — a multi-GB download must not look hung."""
    say(f"        pulling {model} — one-time download, this takes a while")
    last = -10
    try:
        for part in client.pull(model, stream=True):
            total, done = getattr(part, "total", 0) or 0, getattr(part, "completed", 0) or 0
            if total:
                pct = int(done / total * 100)
                if pct >= last + 10:
                    last = pct
                    say(f"        {pct:3d}%  {size(done)} / {size(total)}")
    except Exception as exc:
        say(f"        pull failed: {exc}")
        return False
    say("        pull complete")
    return True


def ensure_embedder() -> bool:
    """Fetch the embedding model into HF_HOME if it is not there yet."""
    from arag.retrieval import embedder_path

    try:
        embedder_path()
        step(3, 4, " embedder", f"ok ({settings.embedding_model})")
        return True
    except Exception:
        pass

    say(f"        downloading {settings.embedding_model} (one-time, ~2.2 GB)")
    try:
        embedder_path(download=True)
    except Exception as exc:
        step(3, 4, " embedder", "MISSING")
        box(
            "the embedding model could not be downloaded",
            [
                f"{type(exc).__name__}: {str(exc)[: W - 6]}",
                "",
                "retrieval needs it; the app cannot answer without it.",
                "it is fetched from huggingface.co on first start,",
                "then cached in the hf-cache volume.",
            ],
        )
        return False
    step(3, 4, " embedder", "ok (downloaded)")
    return True


def index_status() -> tuple[int, list[str]]:
    """(chunk count, filing descriptions). Opens and closes its own client."""
    from qdrant_client import QdrantClient

    client = QdrantClient(path=settings.qdrant_path)
    try:
        count = client.get_collection(settings.qdrant_collection).points_count or 0
        points, _ = client.scroll(
            settings.qdrant_collection,
            limit=10_000,
            with_payload=["company", "ticker", "fiscal_year"],
            with_vectors=False,
        )
        filings = {
            (p.payload["company"], p.payload["ticker"], p.payload["fiscal_year"]) for p in points
        }
        return count, [f"{c} ({t}) FY{y}" for c, t, y in sorted(filings)]
    finally:
        client.close()  # release the lock for Streamlit


def main() -> int:
    say()
    say("=" * W)
    say("  10-K Analyst - startup checks")
    say("=" * W)
    say(f"  ollama   {settings.ollama_base_url}")
    say(f"  model    {settings.llm_model}")
    say(f"  index    {settings.qdrant_path} (collection: {settings.qdrant_collection})")
    say(f"  open     http://localhost:{os.environ.get('ARAG_UI_PORT', '8501')}")
    say()

    ok = True
    client = ollama.Client(host=settings.ollama_base_url)

    if wait_for_ollama(client):
        step(1, 4, " ollama reachable", "ok")
    else:
        ok = False
        step(1, 4, " ollama reachable", "UNREACHABLE")
        box(
            "cannot reach the LLM server",
            [
                f"nothing answered at {settings.ollama_base_url}",
                "",
                "in docker:  is the `ollama` service up?  docker compose ps",
                "on host:    set ARAG_OLLAMA_BASE_URL to where it runs",
            ],
        )

    if ok:
        present, size_bytes, available = find_model(client)
        if not present and settings.auto_pull:
            present = pull(client, settings.llm_model)
            if present:
                present, size_bytes, available = find_model(client)
        if present:
            step(2, 4, f" model {settings.llm_model}", f"ok ({size(size_bytes)})")
        else:
            ok = False
            step(2, 4, f" model {settings.llm_model}", "MISSING")
            box(
                "the LLM has not been downloaded yet",
                [
                    "the UI will start, but every question will fail.",
                    "",
                    "run this once (~10 GB):",
                    f"    docker compose exec ollama ollama pull {settings.llm_model}",
                    "    (or: make pull-model)",
                    "",
                    "or set ARAG_AUTO_PULL=1 to pull on startup instead.",
                    "",
                    f"installed now: {', '.join(available) if available else 'nothing'}",
                ],
            )
    else:
        step(2, 4, f" model {settings.llm_model}", "skipped (no server)")

    if not ensure_embedder():
        ok = False

    try:
        count, filings = index_status()
        step(4, 4, " index", f"ok ({count} chunks, {len(filings)} filings)")
        for f in filings:
            say(f"        - {f}")
    except Exception as exc:
        # embedded Qdrant is single-process: `make check` on a serving container hits this
        if "already accessed" in str(exc):
            step(4, 4, " index", "in use by the running app")
        else:
            ok = False
            step(4, 4, " index", "UNREADABLE")
            box(
                "the vector index could not be opened",
                [
                    f"{type(exc).__name__}: {str(exc)[: W - 6]}",
                    "",
                    "the index ships with the repo; rebuild it with:",
                    "    make ingest",
                ],
            )

    say()
    say("  ready - starting the API" if ok else "  starting the API with problems above")
    say("=" * W)
    say()
    return 0  # never block startup


if __name__ == "__main__":
    sys.exit(main())
