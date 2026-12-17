# Nimbus Support Agent — LangGraph RAG, tools, memory, HITL, and evals

A small, reproducible LangGraph support agent over a fictional cloud-storage product
(**Nimbus**) with:

- **RAG** over a 12-document markdown corpus (51 heading-aware sections, BM25 retrieval).
- **Three tools**: `search_docs`, `lookup_account` (SQLite), `request_refund` (policy
  check in code + human-in-the-loop approval via LangGraph `interrupt()`).
- **Memory** via a LangGraph checkpointer and a query-rewrite node for follow-up turns.
- **Grounded answers** with `[doc_id § Section]` citations and a deterministic citation
  repair pass for numeric model citations.
- **Isolated baseline** (naive fixed-size chunks, one LLM call, no tools/memory) and a
  **24-case eval harness** with code graders plus an LLM-as-judge.
- **Local JSONL tracing** (with optional LangSmith export) and a **Streamlit demo**.

> Nimbus, its plans, policies, and accounts (`ACC-XXXX`) are fictional. All numbers in
> this README come from the committed [`evals/reports/results.json`](evals/reports/results.json)
> run on 2026-12-17.

**Live demo:** <https://similarly-nelson-achievements-alike.trycloudflare.com>

## Status

`v0.1.0` — reference implementation and eval fixture, not a production service. CI is green on the current tree and the 24-case eval run is committed in [`evals/reports/results.json`](evals/reports/results.json) (2026-12-17). The public demo uses a free model key and a temporary Cloudflare quick tunnel, so it may be rate-limited or unavailable; run it locally for a dependable check.

## Problem

Support answers need more than a single LLM call:

1. Product and policy questions must be **grounded in documentation** and cite sources.
2. Account questions need **structured lookups**, not guesses.
3. Refunds change state and need a **deterministic policy check and human approval**.
4. Follow-up questions require **conversation memory**.
5. Every change to prompts or routing should be measured against a **fixed eval set**.

This repository implements that loop end-to-end and shows the measured difference
between a naive RAG baseline and the improved agent.

## Architecture

```mermaid
flowchart TD
    U[User message] --> R["rewrite node<br/>resolve follow-ups into a standalone query"]
    R --> A["agent node<br/>LLM bound to 3 tools"]
    A -->|tool call| T[ToolNode]
    T -->|search_docs| KB[(12 markdown docs<br/>51 heading-aware chunks / BM25)]
    T -->|lookup_account| DB[(SQLite accounts<br/>8 fictional accounts)]
    T -->|request_refund| E{"eligibility check in code"}
    E -->|not eligible| T
    E -->|eligible| H["interrupt(): human approval"]
    H -->|approved| RF[record refund in SQLite]
    H -->|rejected| NO[no refund recorded]
    RF --> T
    NO --> T
    T --> A
    A -->|no tool calls| F["finalize node<br/>normalize + repair numeric citations"]
    F --> OUT[Answer + citations]
    CP[(checkpointer<br/>thread memory)] -.-> R
    CP -.-> A
```

### Agent graph (`src/nimbus/graph.py`)

| Node | Role |
| --- | --- |
| `rewrite` | For follow-up turns only, asks the LLM for a standalone search query from recent history. Skipped on the first turn. |
| `agent` | Calls the chat model with the system prompt and bound tools; loops through `ToolNode` until it answers. |
| `tools` | LangGraph `ToolNode` for `search_docs`, `lookup_account`, `request_refund`. |
| `finalize` | Normalizes citation brackets, maps numeric citations like `[1]` back to the actual retrieved `doc_id` using the tool output, and validates citation ids against the corpus. |

Memory is a LangGraph checkpointer keyed by `thread_id` (`InMemorySaver` by default).
`request_refund` calls `interrupt({...})` for eligible refunds; the graph pauses until a
caller resumes it with `Command(resume={"approved": true|false})`. Eligibility (14-day
window, amount, no payment on record) is computed in `db.refund_eligibility`, not by the LLM.

### Baseline (`src/nimbus/baseline.py`)

The baseline is deliberately stateless and simple: fixed 600-character chunks with
100-character overlap (ignoring headings), raw BM25 over chunk text, top-3 passages, and
one LLM call instructing it to answer from context. It has no tools, no citations, no
memory, and no approval flow. It sees only the final user message of multi-turn cases
because it cannot use history.

## Evals

`evals/cases.jsonl` contains **24 cases** in six categories:

| Category | Cases | What is tested |
| --- | --- | --- |
| `rag` | 6 | Policy/product facts from the corpus |
| `tool` | 4 | Account lookups (plan, storage, refunds, payment method) |
| `multi_hop` | 4 | Documentation + account data or two documents |
| `refusal` | 4 | Unanswerable/out-of-scope questions |
| `memory` | 3 | Multi-turn follow-ups on the same `thread_id` |
| `refund_hitl` | 3 | Approval, rejection, and ineligible refund flows |

Grading has two deterministic layers and one model layer:

- **Code grader — answer checks**: required fact groups, forbidden strings, refusal
  detection. Applied to both systems.
- **Code grader — protocol checks**: expected citation doc ids, expected tool calls,
  `interrupt()` payload/account, refund row actually written to SQLite (or not). These
  are the capabilities the improved agent is meant to provide; the baseline has no tools,
  citations, or interrupt support, so it cannot pass them.
- **LLM-as-judge**: 1–5 correctness and 1–5 grounding against the reference answer; a
  case passes the judge at ≥4 on both scales. Extra accurate details are allowed.

A case passes **end-to-end** when answer checks, protocol checks, and the judge all pass.

### Results (real run, 2026-12-17)

- Generator (both baseline and improved): `gemini-2.5-flash`
- Judge: `gemini-2.5-flash-lite` (re-run on the final rubric/references with
  `--rejudge`; see [`evals/reports/results.json`](evals/reports/results.json) `meta`)
- Clock frozen with `AS_OF_DATE=2026-12-17`

| Metric | Baseline | Improved |
| --- | --- | --- |
| Answer checks (facts/refusal) | 14/24 (58.3%) | **24/24 (100%)** |
| Protocol checks (citations/tools/HITL) | 4/24 (16.7%) | **24/24 (100%)** |
| LLM-judge pass (correctness ≥4, grounding ≥4) | 15/24 (62.5%) | **24/24 (100%)** |
| **End-to-end pass** | **4/24 (16.7%)** | **24/24 (100%)** |
| Mean judge correctness (1–5) | 3.67 | **5.00** |
| Mean judge grounding (1–5) | 3.58 | **5.00** |
| Citation check pass | 0/12 | **12/12** |
| Tool-use check pass | 0/20 | **20/20** |
| Refusal cases (answer) | 4/4 | 4/4 |
| Memory cases (end-to-end) | 0/3 | **3/3** |
| Refund HITL cases (end-to-end) | 0/3 | **3/3** |
| Mean latency per case | 0.43 s | 1.04 s |

Per-category breakdown (answer / end-to-end):

| Category (n) | Baseline answer | Baseline e2e | Improved answer | Improved e2e |
| --- | --- | --- | --- | --- |
| `rag` (6) | 6/6 | 0/6 | 6/6 | 6/6 |
| `tool` (4) | 0/4 | 0/4 | 4/4 | 4/4 |
| `multi_hop` (4) | 2/4 | 0/4 | 4/4 | 4/4 |
| `refusal` (4) | 4/4 | 4/4 | 4/4 | 4/4 |
| `memory` (3) | 2/3 | 0/3 | 3/3 | 3/3 |
| `refund_hitl` (3) | 0/3 | 0/3 | 3/3 | 3/3 |

**Reading the baseline honestly:** naive RAG already answers all six single-hop
documentation questions, so the baseline is not a strawman on factual retrieval. It
loses on everything that requires the agent architecture: account lookups, multi-hop
policy questions, follow-up memory, citations, tool traces, and refund approvals. The
judge also exposes the tradeoff: the improved agent is slightly slower (≈1.0 s vs
≈0.4 s per case) because it can make multiple tool/LLM steps.

Per-case answers, grader details, tool calls, interrupt payloads, and judge rationales
are in `evals/reports/results.json`.

### Reproduce the eval run

```bash
cp .env.example .env   # add keys; or export variables directly
export LLM_PROVIDER=gemini LLM_MODEL=gemini-2.5-flash LLM_API_KEY=...
export JUDGE_PROVIDER=gemini JUDGE_MODEL=gemini-2.5-flash-lite JUDGE_API_KEY=...
export AS_OF_DATE=2026-12-17
uv run python evals/run_evals.py --system both \
  --out evals/reports/results.json \
  --trace-cases rag-01,multi-01,refund-01
```

Notes:

- LLM sampling is not bit-for-bit deterministic; the committed JSON is the exact run
  referenced by the tables above.
- `--rejudge evals/reports/results.json` re-runs only the judge against stored answers,
  which is how the final judge/rubric pass was produced without regenerating answers.
- The baseline is stateless, so for multi-turn cases only the final user message is sent
  (earlier turns would be ignored by design).
- Offline unit tests never call the API; `pytest` runs with no keys.

## Tracing

- **Local (always on when requested):** `LocalTraceCallback` writes one JSONL span per
  chain, LLM call, and tool call to `traces/<run_id>.jsonl`. Real sample traces from the
  eval run are committed in [`traces/`](traces/): a RAG call, a multi-tool call, and a
  refund approval that pauses and resumes.
- **LangSmith (optional):** set `LANGSMITH_API_KEY` (and optionally
  `LANGSMITH_PROJECT`); `enable_langsmith_if_configured()` enables LangChain's standard
  LangSmith tracing. No screenshots or fabricated trace images are included.

## Run locally

Requirements: Python 3.11+ and [`uv`](https://github.com/astral-sh/uv).

```bash
uv sync
cp .env.example .env    # set a model key (Groq/OpenAI-compatible or Gemini)
uv run streamlit run app.py
```

Open <http://localhost:8501>. Useful things to try:

- `How much storage does the Team plan include?` → cited answer from `plans`.
- `What plan is ACC-1042 on and when does it renew?` → `lookup_account`.
- `Does the Pro plan support SAML SSO?` → refusal/negative answer with citations.
- `Account ACC-3310 wants a refund for its most recent charge.` → the graph pauses and
  the UI asks for **Approve / Reject**; nothing is refunded until approved.
- `What is the CEO's home address?` → refusal without invented facts.

### Model configuration

The agent supports two provider shapes (see `.env.example`):

- `LLM_PROVIDER=openai` (default): any OpenAI-compatible chat endpoint. Defaults target
  Groq (`https://api.groq.com/openai/v1`, `openai/gpt-oss-120b`).
- `LLM_PROVIDER=gemini`: native Google SDK (`gemini-2.5-flash`). Use this for Gemini
  when tools are involved: Google's OpenAI-compatible endpoint does not preserve thought
  signatures across tool loops in LangChain, while `langchain-google-genai` does.

`request_refund` determines eligibility in code and always interrupts for human
approval when eligible. Refund decisions in the demo are local UI buttons; there is no
authentication in front of the demo.

## Project layout

```
corpus/                 # 12 fictional Nimbus markdown documents
data/accounts.json      # seed for 8 fictional accounts (SQLite is created at runtime)
src/nimbus/
  config.py             # env provider config, paths, AS_OF_DATE
  retrieval.py          # naive fixed chunks vs heading-aware chunks, BM25
  db.py                 # SQLite accounts + refund policy + refunds table
  tools.py              # search_docs, lookup_account, request_refund (interrupt)
  prompts.py            # agent, rewrite, baseline, and judge prompts
  graph.py              # LangGraph StateGraph, citation repair, ask/resume API
  baseline.py           # naive one-shot RAG baseline
  llm.py                # OpenAI-compatible / Gemini chat model factory
  tracing.py            # JSONL callback + optional LangSmith
app.py                  # Streamlit chat demo with approval buttons
evals/
  cases.jsonl           # 24 eval cases
  graders.py            # code graders + judge parsing
  run_evals.py          # reproducible runner, aggregation, --rejudge
  reports/results.json  # real baseline vs improved run
traces/                 # real local JSONL sample traces
tests/                  # offline pytest suite (fake model, temp SQLite)
```

## CI

`.github/workflows/ci.yml` runs on pushes and pull requests:

1. `uv sync --frozen --python 3.12`
2. `uv run ruff check .`
3. `uv run ruff format --check .`
4. `uv run pytest` (offline; fake chat model and temporary SQLite, no API keys)

## Limitations

- **Fictional, small corpus.** 12 documents and 8 accounts; this is a demonstration and
  eval fixture, not a production system.
- **Lexical retrieval only.** BM25 with a small suffix stripper, no embeddings or
  reranker. Heading-aware chunking and metadata indexing helped, but paraphrased
  queries can still retrieve poorly.
- **In-memory checkpointer in the demo.** Conversation state is lost when the Streamlit
  process restarts. `SqliteSaver` can be substituted via the checkpointer argument in
  `NimbusAgent`.
- **Refund approval is a demo gate.** The interrupt is real (the graph state pauses and
  waits for `Command(resume=...)`), but the demo has no login/RBAC and is not a payment
  integration.
- **LLM judge variance.** The judge is a separate Gemini Flash-Lite model with a short
  rubric; this run was re-judged once after reference/rubric clarifications. Judge
  rationales are kept per case in `results.json` so disagreements can be audited.
- **Free-tier limits.** The public demo uses a free model API key and a temporary
  Cloudflare quick tunnel from the author's machine, so it may be rate-limited or
  unavailable after the tunnel/project stops, and the tunnel URL changes on restart.
  The hosted demo pins `AS_OF_DATE=2026-12-17` so the refund flow stays demonstrable.
  Run it locally for a dependable check.
- **Single provider configuration.** The eval numbers were produced with Gemini 2.5
  Flash; other models will produce different scores.

## Links

- Live demo: <https://similarly-nelson-achievements-alike.trycloudflare.com>
- Committed eval report: [`evals/reports/results.json`](evals/reports/results.json)
- Sample traces: [`traces/`](traces/)
- Repository: <https://github.com/yqecea/nimbus-support-agent>

## License

MIT — see [`LICENSE`](LICENSE).
