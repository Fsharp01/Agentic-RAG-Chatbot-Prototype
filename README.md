# 10-K Analyst — Agentic RAG Chatbot

An agentic RAG prototype over SEC 10-K annual reports (Apple FY2025, Microsoft FY2026,
Tesla FY2025), built with LangGraph, Gemma 4 E4B and BGE-M3 — fully local, no paid APIs.

## Quick start

The only prerequisite is Docker with Compose. No Python, no Ollama install, no model
downloads by hand — one command brings up all three services and everything they need.

```bash
make up                        # use this: plain compose skips the GPU overlay (see below)
```

Then open **http://localhost:8501** and ask *"What was Apple's net sales in FY2025?"*

### What that command actually does

| # | Stage | What happens |
|---|---|---|
| 1 | build `api` | installs deps, then **ingests `data/raw/` into a Qdrant index baked into the image**: PDF → NFKC normalization → table detection → section-aware chunks → BGE-M3 dense+sparse vectors (~7 min on CPU) |
| 2 | build `ui` | Streamlit only — no torch, no index, no weights |
| 3 | start `ollama` | a healthcheck gates the `api` until the model server answers |
| 4 | start `api` | pulls `gemma4:e4b` into the `ollama-models` volume and BGE-M3 into `hf-cache` (~12 GB on a first run, connection-bound), runs four startup checks, serves `:8000` |
| 5 | start `ui` | serves `:8501` and talks to the API over HTTP |

`make logs` follows all of it. Later runs skip almost all of this: the weights live in named
volumes and the index is already inside the `api` image, so startup is seconds.

If a step fails you get a readable line rather than a broken first question — see
[startup checks](#docker). To run it without Docker, see
[Local development](#local-development-without-docker).

### Why the index is built instead of committed

Qdrant runs in embedded, file-backed mode here, so `data/qdrant/` **could** simply be
committed and shipped with the repo — and an earlier revision of this project did exactly
that. It is now derived instead: ingestion runs during the `api` image build, and the
directory is gitignored.

The reason is staleness. A committed index silently drifts from `data/raw/` — nothing in the
repo proves the vectors match the PDFs, and a corpus change that skips a re-ingest is
invisible until an answer cites a document that is no longer there. Building it during the
image build makes the index correct by construction: the vectors *are* the corpus that
ships. It also keeps a ~10 MB binary blob out of the git history.

The trade-off is ~7 minutes of build time, paid once per corpus change. In exchange, "add a
filing" is the whole workflow — drop a PDF into `data/raw/`, rebuild — with no artifact to
regenerate and re-commit by hand. `make ingest` does the same thing locally.

## Requirements at a glance

Each task requirement, in the brief's order — what was built and where it is detailed:

| Requirement | Delivered | Details |
|---|---|---|
| Problem choice + justification (relevance, user need, why agentic) | 10-K analysis for analysts/auditors: exact cited figures + computed answers | [Problem & motivation](#problem--motivation) |
| Agentic workflow, ≥ 5 nodes, autonomous decisions, decomposition, state | **8-node** main graph: router & validator decide (conditional routing / `Command`), planner decomposes, parallel execution via `Send`, reducer-managed state | [Architecture](#architecture) |
| ≥ 2 tools, ≥ 1 non-retrieval | **3 tools**: RAG retrieval, **calculator** (non-retrieval, formula-traced), **read_image** (non-retrieval, multimodal) | [Main graph](#main-graph-8-nodes) |
| Dedicated RAG subgraph, callable, not counted in the 5 | `rag.py`: retrieve → grade → rewrite loop, own state schema, independently invocable | [RAG subgraph](#rag-subgraph-separate-callable-not-counted-above) |
| Free-choice text data source, quality processing, scalable integration | 3 SEC 10-K PDFs; NFKC + table-aware extraction; drop-in corpus (metadata parsed from cover pages) | [Data & ingestion](#data--ingestion) |
| Local open-source LLM, no paid APIs, trade-offs justified | `gemma4:e4b` via Ollama; measured trade-offs (thinking mode 5.4× latency, temp 0) | [Model choices](#model--embedding-choices) |
| Streamlit UI showing the agent's main steps **and the RAG process result** | Live node-by-node panel — route, plan, per-step docs retrieved + grader sufficiency, validator verdict — then the answer citing filing and Item; image attach, per-thread memory | [UI](#ui) |
| Containerized, Dockerfile mandatory, compose bonus | Separate `ui` / `api` images + `ollama`; index built during the image build; weights pulled into volumes; startup checks | [Docker](#docker) |
| Functional eval, 10–20 questions, down to node level | 13 questions, **11–12/13 over two runs** (router accuracy 13/13), stable vs flaky failures separated and root-caused | [Evaluation](#evaluation) |
| Load test 50–200 queries: latency, bottleneck, 1–2 optimizations | 60 queries, p50 13.2 s / p95 28.0 s, per-node time attribution, 3 measured optimizations | [Load test](#load-test--bottleneck-analysis) |
| README: problem, architecture + decisions, results, install guide | this document | — |

## Problem & motivation

10-K filings are the primary source of truth for company financials: dense (100–300 pages),
legally standardized, and read under time pressure by analysts, auditors and accountants.
Their need is not fluent summaries but **exact figures, fast, with provenance** — and derived
answers ("revenue growth YoY") that require finding two numbers *and* computing on them.

Why agentic RAG rather than plain RAG:

- **Decomposition** — comparison questions become per-company/per-year retrieval subtasks,
  executed in parallel.
- **Tool delegation** — arithmetic goes to a deterministic calculator (LLMs are unreliable at
  it; in accounting a wrong number is worse than none). Every computation returns a formula
  trace that appears in the answer.
- **Self-checking** — retrieved chunks are graded before use; insufficient retrieval triggers
  query rewriting; a validator judges the assembled evidence before synthesis.
- **Honest refusals** — questions the corpus cannot answer are declined explicitly, stating
  what the knowledge base covers, instead of guessing.
- **Maintainability** — every node is a plain function, independently testable; the RAG
  subgraph compiles and runs standalone (see per-node evaluation below).

## Architecture

### Main graph (8 nodes)

```
                 ┌─ direct ───────────────────────────────────────────────┐
START → router ──┤                                                        ├→ END
                 └─ [read_image] → planner → execute_step (∥ via Send)    │
                                       │           │                      │
                                       └────── dispatcher → validator → synthesizer
                                                    ↑           │
                                                    └── Command: bounded retrieval retry
```

- **router** — structured-output classification (`direct` | `research`); image presence is
  detected deterministically, no LLM call.
- **direct** — terminal branch for questions needing no retrieval (greetings, "what can you
  answer?"): replies from the corpus summary and conversation history, skipping the pipeline.
- **read_image** — Gemma 4 vision transcribes an uploaded screenshot (tables → labeled rows)
  into evidence usable by planning, retrieval and calculation. Chosen from observed user
  behavior: pasting a screenshot (a table from a report, a chart from a deck) is the fastest
  way to fill a knowledge gap mid-conversation — far quicker than transcribing figures by
  hand. Extracted figures are cross-checkable against the corpus, which suits an audit-minded
  audience.
- **planner** — decomposes the question into typed steps (`retrieve` | `calculate`) with
  optional ticker/fiscal-year filters; corpus-aware (the filing list is read from the index,
  never hardcoded).
- **execute_step** — the only place tools run. Independent retrieval steps fan out in
  parallel via the `Send` API; results merge through a state reducer.
- **dispatcher** — two-phase execution: `calculate` steps run only after all retrievals have
  merged their evidence (dependency handling).
- **validator** — LLM-as-judge verdict (`ok` | `bad` | `gap`) returned as a `Command`:
  ok → synthesize; bad → remedial retrieval; gap → honest refusal naming what the corpus
  covers. Bounded by a retry budget — the model votes, the graph decides.
- **synthesizer** — citation-forced answer: `[TICKER FY Item N]` for filings, `[CALC]` with
  the formula for computed values.

### RAG subgraph (separate, callable, not counted above)

```
retrieve (hybrid dense+sparse, RRF fusion, metadata filters)
   → grade (structured output, strict)
   → sufficient? return : rewrite query → retrieve   (bounded, max 2 rewrites)
```

Pure retrieval: no fallback logic inside — on failure it returns `sufficient=false` and lets
the validator decide.

> **Descoped: web-search fallback.** A keyless web-search tool was built for a narrow,
> deliberate purpose: information *relevant to the corpus but outside it in time* — fiscal
> years newer than the ingested filings, current market data — triggered by the validator's
> `gap` verdict, never as general-purpose search. It passed its eval case, but manual
> testing showed the 4B gap-vs-bad judgment misfired often enough that the feature cost
> more trust than it added capability — so it was removed. The `gap` verdict, its natural
> integration hook, remains. Own state schema; independently invocable (`run_rag`).

### Model & embedding choices

| Piece | Choice | Trade-offs |
|---|---|---|
| LLM | `gemma4:e4b` (Ollama) | 4.5B effective / 8B params: fits 16GB unified memory; native tool calling; multimodal (image input); 128K context. Thinking mode **disabled** for judgment calls — measured 5.4× latency cost (16.6s → 3.1s per grading call) for marginal quality gain. temperature=0. |
| Embedder | BGE-M3 | Dense (1024-d) **and** sparse lexical weights from one model → hybrid retrieval via Qdrant RRF fusion. Financial queries hinge on exact terms ("net sales", ticker names) where dense-only retrieval is weak. |
| Vector store | Qdrant, embedded mode | File-backed, in-process — no DB service. The index (10 MB) is built from the committed PDFs during the image build, so it is never stale relative to the corpus; `make ingest` reproduces it locally. Trade-off: single-process access, which the api/ui split contains to one service. |
| Structured output everywhere | `with_structured_output` (Pydantic) | Routing/grading decisions are constrained JSON choices — far more reliable at 4B than free-form agent loops. Deterministic guards catch degenerate outputs (e.g. empty plans fall back to single-step retrieval). |

### Data & ingestion

Offline pipeline (`make ingest`), separate from the serving graph: PDF → NFKC normalization
→ table detection (each table appended as header-labeled rows so figures keep their year
columns) → section-aware chunking along 10-K Items → BGE-M3 dense+sparse → idempotent
Qdrant upsert.
Corpus is **dynamic**: drop any 10-K PDF into `data/raw/` and re-run — company, ticker and
fiscal year are parsed from the standardized cover page; prompts and UI read the filing list
from the index. Automated acquisition (e.g. crawl4ai against EDGAR) is the scaling path,
deliberately out of scope.

Hard-won processing details (both silently degrade retrieval if missed):

- Apple's PDF uses **ligature glyphs** (`ﬁscal` ≠ `fiscal`) and non-breaking spaces — without
  Unicode NFKC normalization, sparse/keyword matching fails on affected tokens.
- The Item 7 heading is ~94 characters — a naive "headings are short lines" filter mislabels
  every chunk after Item 6.
- Fiscal calendars differ per company (Microsoft's FY2026 = Jul 2025–Jun 2026): every chunk
  carries `fiscal_year` + `period_end` metadata, and the planner resolves "latest fiscal
  year" per company from the corpus list.

## UI

Streamlit chat (`make ui`, or the `ui` compose service) — a pure API client, no graph code.
The requirement to "show the agent's main steps" is met literally: the backend streams the
graph's node updates (`stream_mode="updates"`) over SSE and the UI renders them into a live
status panel as they arrive — the route decision, the plan with its
typed steps, each tool execution with document counts and sufficiency, validator verdicts
and retries — before the final cited answer renders. Images attach directly in the chat
input; each conversation is a checkpointer thread (follow-ups like "and for Microsoft?"
resolve from history), and "New conversation" starts a fresh thread.

## Evaluation

13-question eval set (`eval/questions.json`) across five categories: routing, single-fact
lookup, calculation, comparison, qualitative. Gold numbers verified against
the source filings. Run `make eval`: it logs PASS/FAIL per question with the checks that
fired, then per-category totals and router accuracy, and writes `results/eval.json`.

**Result: 11/13 and 12/13 over two runs** of the current code (NVIDIA DGX Spark, CUDA),
router accuracy 13/13 in both. Running it twice was deliberate — one score cannot tell a
broken question from an unstable one:

| | run 1 | run 2 | reading |
|---|---|---|---|
| overall | 11/13 | 12/13 | 11 questions pass in both |
| `calc-2` Tesla revenue change | FAIL | PASS | **flaky** — retrieval variance, not arithmetic |
| `calc-3` iPhone share of net sales | FAIL | FAIL | **stable failure**, root-caused below |
| router accuracy | 13/13 | 13/13 | stable |

`calc-2` is worth reading closely. Retrieval missed Tesla's revenue table, and the system
declined to answer instead of inventing a figure — the designed behaviour, scored identically
to a wrong answer. The suite measures "did the gold number appear", so an honest refusal and
a hallucination are indistinguishable to it. That is a limitation of the scoring, not of the
run, and fixing it means scoring refusals as their own outcome.

An earlier round scored 13/13 on Apple Silicon (Metal), before the planner prompt gained its
`difference`/`sum`/`average` triggers. Two variables moved at once — prompt and inference
backend, and greedy decoding is not bit-identical across CUDA and Metal — so that number is
not comparable to these. The figures above are the ones that correspond to the code in this
repository.

The development history is part of the methodology — three measured rounds on Apple Silicon,
each driven by failure analysis of the previous:

| Category | Run 1 | Run 2 | Run 3 | Fix applied |
|---|---|---|---|---|
| direct routing | 2/2 | 2/2 | 2/2 | — |
| single-fact | 4/5 | 4/5 | **5/5** | table-aware extraction at ingestion (see below) |
| calculation | 1/3 | 3/3 | **3/3** | run 2: worked table-example in prompts; run 3: required operand fields + numeric-line filtering (optional JSON fields get skipped by small models) |
| comparison | 1/1 | 1/1 | 1/1 | — |
| qualitative | 2/2 | 2/2 | **2/2** | run 3 regression fixed by exposing filing period-ends to the synthesizer |

**The hardest failure class — flattened tables.** Multi-year figures live in table rows
whose column headers (the years) are lost by plain text extraction; run 1 answered one such
question with the *wrong year's* number. Run 2's prompt mitigation converted that to an
honest refusal; the real fix landed in run 3: ingestion detects tables (`pymupdf`
`find_tables`) and appends each as header-labeled rows (`[table | columns: 2025 | 2024 |
2023]` … `Total revenues | 94,827 | 97,690 | 96,773`), so every chunk carries its year
semantics. This also cut calculation latency ~2× by eliminating failed-extraction retries.

Per-node observations from development (smoke tests):

- Grading with thinking disabled is stricter — on one query it forced an extra rewrite that
  landed a *better* chunk (the exact net-sales total).
- The rewrite loop's bound was verified with a nonsense query: terminates at `rewrites=2`,
  `sufficient=false`, no hallucinated answer.
- The self-correction loop was verified live: a failed calculation (missing operand) is
  retried automatically after the validator's remedial retrieval supplies the evidence.

## Known limitations

One failure is stable and reproducible across runs. It is documented rather than papered
over, because the cause is in how the data is represented, not in the prompt.

**A 10-K labels several different tables the same way.** Apple reports net sales twice over:
once broken down by product, once by geographic segment. Both are introduced as "net sales",
both are wide, and both carry three fiscal years side by side:

```
by product     iPhone   $ 209,586  4 %  $ 201,183  — %  $ 200,583
by geography   Americas $ 178,353  7 %  $ 167,045  3 %  $ 162,560
```

Chunking flattens each table into text and keeps the row label, but nothing records *which
breakdown the row came from*. To the retriever and to the operand extractor, a chunk holding
the geography table is every bit as much "Apple net sales" as the product one.

`calc-3` is where that bites. Asked what share of Apple's FY2025 net sales came from the
iPhone, the plan, the operation and the divisor are all correct — the dividend is not:

```
(167,045 / 416,161) * 100 = 40.14 %      # answered — Americas, FY2024
(209,586 / 416,161) * 100 = 50.36 %      # correct  — iPhone, FY2025
```

Both axes wrong at once: the geographic breakdown instead of the product one, and the prior
year instead of the current one. The same class appears in cross-metric arithmetic — asked
for the difference between Microsoft's net income and revenue, the calculator received
`133,749 − 101,832`, two year columns of a single cash-flow row.

This is not a prompt bug. The distinction the model needed — product table vs geography
table — was destroyed at ingestion, and no instruction can recover information the chunk no
longer carries. Prompting lowers the failure rate; it cannot fix it. Single-metric arithmetic
across years (`calc-1`, `calc-2`) works, because there only one table is in play.

**The fix is to keep what flattening throws away.** Ingestion already detects tables and
reads their column headers; it also sees the caption above them ("net sales by reportable
segment"). That is enough to emit numeric facts as structured metadata —
`(ticker, fiscal_year, breakdown, metric, value)`, where `breakdown` distinguishes the
product table from the geographic one — alongside the text chunks. Operand selection then
becomes a lookup over typed fields: *iPhone, product breakdown, FY2025* resolves to exactly
one number or to none. The model's only job is naming the metric, never parsing digits out
of a flattened row, and the calculator's inputs become auditable — which is the point for
the users this is built for.

Three smaller ones:

- **Retrieval is not deterministic run to run.** `calc-2` failed one run and passed the next
  on identical inputs. When it misses, the system refuses rather than guessing — the right
  failure mode, but it means a single eval run understates or overstates the score.
- **The `gap` verdict does not reach the synthesizer.** The validator can judge a question
  unanswerable from the corpus, but the verdict is not carried in state, so the honest-refusal
  wording only triggers when retrieval returned nothing at all. The validator can likewise
  return `ok` after a remedial retrieval that came back `sufficient=false`.
- **The eval set exercises `pct_change` and `margin` only** — not `diff`, `sum` or `avg` —
  and has no image or out-of-corpus question. Passing it says less about the multimodal and
  refusal paths than about retrieval and single-metric calculation.

## Load test & bottleneck analysis

`make loadtest` — sequential closed-loop, 60 queries sampled from a representative pool,
per-node time attribution from stream events. Every query is logged as it runs and the
summary below is printed at the end, then written to `results/loadtest.json` (a run
artifact, regenerated per run, not committed).

Measured on the dev machine (MacBook M4, 16 GB, host Ollama on Metal), 60 queries. Run
twice — before and after the table-extraction fix — because reliability fixes turned out
to be the biggest performance lever:

| Metric | Before table fix | **Final** |
|---|---|---|
| Wall clock / throughput | 25.1 min / 2.39 q·min⁻¹ | **16.1 min / 3.73 q·min⁻¹** |
| Latency p50 / mean | 14.8 s / 25.1 s | **13.2 s / 16.1 s** |
| Latency p95 / max | 73.2 s / 82.4 s | **28.0 s / 31.4 s** |
| Mean, calc questions | 59.8 s | **26.6 s** |
| Mean, fact questions | 14.2 s | **11.5 s** |

The p95 collapse (73 s → 28 s) is the headline: the old tail latency was failed
calculator-extraction retry chains (extract → fail → remedial retrieval → re-extract);
once chunks carried year-labeled table rows, extraction succeeds first-try and the retry
chains disappeared. Reliability and latency were the same problem.

Per-node share of total time (final run): `execute_step` **42.0 %** (contains the RAG
subgraph's LLM grading and calculator operand extraction), synthesizer 18.6 %, planner
16.3 %, validator 11.1 %, router 8.6 %, dispatcher ≈ 0 %.

**Bottleneck.** The single Ollama instance serving all LLM calls sequentially. Retrieval
(embed + hybrid search) is ~milliseconds and the pure-Python dispatcher is free — the
latency profile is purely "number of LLM calls × sequential model server". Concrete,
measured optimizations:

1. **Disable thinking mode for judgment calls** — already applied; measured 5.4× per-call
   speedup (16.6s → 3.1s) at equal task success on grading.
2. **Small dedicated model for router/grader** — a ~1B model for constrained-choice JSON
   decisions would cut the two hottest call sites' latency further; quality risk is
   measurable per node with `make eval`.
3. **Serve with continuous batching** (vLLM-style) on server hardware — the graph already
   issues parallel requests; only the local single-request server serializes them.

## Docker

Three services, frontend separated from backend:

| Service | Image | Holds |
|---|---|---|
| `ui` | 630 MB | Streamlit only — talks to the API over HTTP, no torch, no index |
| `api` | 1.8 GB | agent graph, retrieval, embedded Qdrant index, CPU-only torch |
| `ollama` | upstream | the LLM weights |

`make up` is a thin wrapper around `docker compose up --build -d` that adds the GPU overlay
when the nvidia runtime is present, then follows the api logs. **On a GPU machine, prefer
`make up`**: plain `docker compose up` never loads `docker-compose.gpu.yml`, so the LLM
silently serves from CPU and every answer takes minutes instead of seconds. Confirm which
you got with `docker compose exec ollama ollama ps` — the `PROCESSOR` column must read GPU.

Weights are pulled at runtime into named volumes rather than baked into the images, so they
survive rebuilds and `ARAG_LLM_MODEL` / `ARAG_EMBEDDING_MODEL` can be swapped without
rebuilding anything. The index is the opposite — baked in at build time, for the reasons in
[Why the index is built](#why-the-index-is-built-instead-of-committed).

The API is a real service, published on `${ARAG_API_PORT:-8001}`: `GET /health`,
`GET /corpus`, `POST /chat` streaming the graph node by node over SSE (`/docs` for the
schema). The UI consumes that stream, so its live step panel is the same as before while it
knows nothing about the graph's state shape.

The `api` container runs startup checks before serving, so a missing piece is a readable
line rather than a failure on the first question:

```
[1/4]  ollama reachable................. ok
[2/4]  model gemma4:e4b................. ok (9.6 GB)
[3/4]  embedder......................... ok (BAAI/bge-m3)
[4/4]  index............................ ok (790 chunks, 3 filings)
        - Apple Inc (AAPL) FY2025
        - MICROSOFT CORPORATION (MSFT) FY2026
        - Tesla, Inc (TSLA) FY2025
```

The same problems surface in the browser, so the UI never answers with a traceback.
`make logs` follows them, `make check` re-runs them against a live container, and
`ARAG_AUTO_PULL=0` reports a missing LLM instead of pulling it.

**Ports already taken?** Both host ports are overridable; the containers always serve 8501
and 8000:

```bash
ARAG_UI_PORT=8600 ARAG_API_PORT=8123 make up      # → http://localhost:8600
```

**Build time.** Ingestion runs during the image build on CPU: ~7 min for the three filings.
The embedder is pulled for that step and dropped in the same layer, so it never reaches the
image. Swapping the corpus means dropping PDFs into `data/raw/` and rebuilding.

**GPU is automatic.** `make up` checks for the nvidia container runtime and applies
`docker-compose.gpu.yml` when it is there; without it the stack runs the same, with the LLM
on CPU. Force either way with `ARAG_GPU=1 make up` / `ARAG_GPU=0 make up`. The difference is
large — the same question measured **55 s** on GPU against **6m39** on CPU — so check the
line `gpu: yes` that `make up` prints if answers feel slow, and confirm placement with:

```bash
docker compose exec ollama ollama ps    # size_vram > 0 means it is on the GPU
```

**macOS note:** Docker has no Metal GPU passthrough, so the containerized Ollama is CPU-only
there. For native speed on a Mac, run Ollama on the host and point the backend at it:
`ARAG_OLLAMA_BASE_URL=http://host.docker.internal:11434`. Both images install CPU-only torch
wheels regardless (the CUDA stack adds ~2.9 GB of layers neither container uses — only
Ollama touches the GPU).

## Local development (without Docker)

Prereqs: [Ollama](https://ollama.com) with `ollama pull gemma4:e4b`,
[uv](https://docs.astral.sh/uv/), Python 3.12+.

Frontend and backend are two processes locally, exactly as they are two images in Docker —
so `make api` first, `make ui` in a second terminal. `make ingest` is required once: the
index is derived, not committed.

```bash
uv sync                 # install
make ingest             # build the index from data/raw/ (~7 min, CPU)
make api                # backend on localhost:8000 — startup checks, then serves (/docs)
make ui                 # Streamlit chat on localhost:8501, second terminal
make eval               # functional evaluation (drives the graph directly, no api needed)
make loadtest           # 60-query load test (same)
```

The UI finds the backend at `ARAG_API_URL` (default `http://localhost:8000`); if it is not
up yet the chat says so instead of failing on the first question. On a Mac this path is
much faster than Docker, since host Ollama uses Metal.

## Configuration

All knobs are `ARAG_*` environment variables with working defaults — see
[.env.example](.env.example).

## Repository layout

```
src/arag/
  ingest.py      # offline pipeline: PDF → sections → chunks → embeddings → Qdrant
  retrieval.py   # hybrid dense+sparse search (RRF), corpus summary
  rag.py         # RAG subgraph: retrieve → grade → rewrite loop
  graph.py       # main agent graph (router/planner/executor/validator/synthesizer)
  calculator.py  # deterministic financial math (formula traces)
  llm.py         # single Ollama chat model (thinking off, temp 0, pinned)
  evaluate.py    # eval runner
  loadtest.py    # load test runner
  api.py         # FastAPI backend: /health, /corpus, /chat (SSE node stream)
  preflight.py   # startup checks (ollama, model, embedder, index)
  ui.py          # Streamlit chat with live agent-step visibility — API client only
eval/questions.json
data/raw/        # the three 10-K PDFs (corpus, committed)
data/qdrant/     # embedded vector index (derived, gitignored; make ingest / docker build)
```
