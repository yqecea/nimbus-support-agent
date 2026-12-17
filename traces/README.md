# Sample traces

These JSONL files are real local traces written by `LocalTraceCallback` during the
evaluation run on 2026-12-17 (`evals/run_evals.py --trace-cases rag-01,multi-01,refund-01`):

- `eval-improved-rag-01.jsonl` — single-turn RAG question with `search_docs`.
- `eval-improved-multi-01.jsonl` — multi-tool question (`lookup_account` + `search_docs`).
- `eval-improved-refund-01.jsonl` — `request_refund` pauses on `interrupt()` for human
  approval, then resumes and records the refund.

Each line has `event` (`span_start` / `span_end`), `kind` (`chain`, `llm`, `tool`),
`span_id`, and durations or truncated inputs/outputs. No API keys are present in traces.

To capture LangSmith traces instead, set `LANGSMITH_API_KEY` (and optionally
`LANGSMITH_PROJECT`); `enable_langsmith_if_configured()` turns on LangChain's standard
LangSmith export. No screenshots are included.
