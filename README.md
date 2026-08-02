# 10-K Analyst — Agentic RAG Chatbot

An agentic RAG prototype over SEC 10-K annual reports (Apple FY2025, Microsoft FY2026,
Tesla FY2025), built with LangGraph, Gemma 4 E4B and BGE-M3 — fully local, no paid APIs.

## Requirements at a glance

Each task requirement, in the brief's order — what was built and where it is detailed:

| Requirement | Delivered | Details |
|---|---|---|
| Problem choice + justification (relevance, user need, why agentic) | 10-K analysis for analysts/auditors: exact cited figures + computed answers | [Problem & motivation](#problem--motivation) |
| Agentic workflow, ≥ 5 nodes, autonomous decisions, decomposition, state | **7-node** main graph: router & validator decide (conditional routing / `Command`), planner decomposes, parallel execution via `Send`, reducer-managed state | [Architecture](#architecture) |
| ≥ 2 tools, ≥ 1 non-retrieval | **3 tools**: RAG retrieval, **calculator** (non-retrieval, formula-traced), **read_image** (non-retrieval, multimodal) | [Main graph](#main-graph-7-nodes) |
| Dedicated RAG subgraph, callable, not counted in the 5 | `rag.py`: retrieve → grade → rewrite loop, own state schema, independently invocable | [RAG subgraph](#rag-subgraph-separate-callable-not-counted-above) |
| Free-choice text data source, quality processing, scalable integration | 3 SEC 10-K PDFs; NFKC + table-aware extraction; drop-in corpus (metadata parsed from cover pages) | [Data & ingestion](#data--ingestion) |
| Local open-source LLM, no paid APIs, trade-offs justified | `gemma4:e4b` via Ollama; measured trade-offs (thinking mode 5.4× latency, temp 0) | [Model choices](#model--embedding-choices) |
| Streamlit UI showing the agent's main steps | Chat UI with live node-by-node step panel, image attach, per-thread memory | [UI](#ui) |
| Containerized, Dockerfile mandatory, compose bonus | Self-contained image (code + index + embedder); `ui` + `ollama` compose services | [Docker](#docker) |
| Functional eval, 10–20 questions, down to node level | 13 questions, **13/13**, per-node checks (router accuracy, numeric exactness), 3 measured iterations | [Evaluation](#evaluation) |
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

### Main graph (7 nodes)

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
| Vector store | Qdrant, embedded mode | File-backed, in-process — no DB service. The ingested index (9.5 MB) is committed, so the app answers immediately after clone; `make ingest` reproduces it from the PDFs. Trade-off: single-process access. |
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

Streamlit chat (`make ui`, or the `ui` compose service). The requirement to "show the
agent's main steps" is met literally: every turn streams the graph's node updates
(`stream_mode="updates"`) into a live status panel — the route decision, the plan with its
typed steps, each tool execution with document counts and sufficiency, validator verdicts
and retries — before the final cited answer renders. Images attach directly in the chat
input; each conversation is a checkpointer thread (follow-ups like "and for Microsoft?"
resolve from history), and "New conversation" starts a fresh thread.

## Evaluation

13-question eval set (`eval/questions.json`) across five categories: routing, single-fact
lookup, calculation, comparison, qualitative. Gold numbers verified against
the source filings. Run: `make eval`.

**Result: 13/13 passed** (router accuracy 13/13). The iteration history is part of the
methodology — three measured rounds, each driven by failure analysis of the previous:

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

## Load test & bottleneck analysis

`make loadtest` — sequential closed-loop, 60 queries sampled from a representative pool,
per-node time attribution from stream events. Results: `results/loadtest.json`.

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

## Running it

Prereqs: [Ollama](https://ollama.com) with `ollama pull gemma4:e4b`, [uv](https://docs.astral.sh/uv/), Python 3.12+.

```bash
uv sync                 # install
make ui                 # Streamlit chat at localhost:8501 (host Ollama, Metal-fast)
make ingest             # optional: rebuild the committed index from data/raw/
make eval               # functional evaluation
make loadtest           # 60-query load test
```

### Docker

```bash
make up                 # builds and starts ui + ollama (docker compose up --build -d)
make pull-model         # one-time: pull gemma4:e4b into the ollama volume (~10 GB)
```

Fully containerized: `ui` (Streamlit + graph + embedded Qdrant) and `ollama` services.
**macOS note:** Docker has no Metal GPU passthrough, so the containerized Ollama runs
CPU-only — functional but slow. For native speed on a Mac, run Ollama on the host and point
the container at it: `ARAG_OLLAMA_BASE_URL=http://host.docker.internal:11434`. On a Linux
host with GPU the same compose file runs accelerated. The container image installs CPU-only
torch wheels (the CUDA stack would add ~4 GB of unusable layers on macOS).

### Configuration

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
  ui.py          # Streamlit chat with live agent-step visibility
eval/questions.json
data/raw/        # the three 10-K PDFs (corpus, committed)
data/qdrant/     # embedded vector index (committed; rebuilt by make ingest)
```
