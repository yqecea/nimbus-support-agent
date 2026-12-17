"""Local JSONL tracing for LangChain/LangGraph runs, with optional LangSmith export.

Every run can write a structured trace to traces/<run_id>.jsonl (kept in the repo
as sample evidence). If LANGSMITH_API_KEY / LANGCHAIN_API_KEY is set, LangSmith
tracing is enabled too via the standard LangChain environment variables.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from .config import TRACES_DIR


def enable_langsmith_if_configured() -> bool:
    key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY") or ""
    if not key:
        return False
    os.environ.setdefault("LANGSMITH_TRACING", "true")
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGSMITH_API_KEY", key)
    os.environ.setdefault("LANGCHAIN_API_KEY", key)
    os.environ.setdefault(
        "LANGSMITH_PROJECT", os.getenv("LANGSMITH_PROJECT", "nimbus-support-agent")
    )
    os.environ.setdefault(
        "LANGCHAIN_PROJECT", os.getenv("LANGSMITH_PROJECT", "nimbus-support-agent")
    )
    return True


def _truncate(value: Any, limit: int = 1500) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list, tuple, int, float, bool)):
        text = json.dumps(value, ensure_ascii=False, default=str)
        return value if len(text) <= limit else text[:limit] + "…"
    text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


class LocalTraceCallback(BaseCallbackHandler):
    """Write one JSONL line per chain / LLM / tool span."""

    def __init__(self, path: Path, *, run_id: str, flush: bool = True) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.flush = flush
        self._lock = threading.Lock()
        self._starts: dict[str, float] = {}

    def _emit(self, event: dict) -> None:
        event = {
            "ts": datetime.now(UTC).isoformat(),
            "run_id": self.run_id,
            **event,
        }
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    def _start(self, run_id: Any, name: str, kind: str, inputs: Any) -> None:
        key = str(run_id)
        self._starts[key] = time.perf_counter()
        self._emit(
            {
                "event": "span_start",
                "kind": kind,
                "name": name,
                "span_id": key,
                "inputs": _truncate(inputs),
            }
        )

    def _end(self, run_id: Any, outputs: Any, error: str | None = None) -> None:
        key = str(run_id)
        start = self._starts.pop(key, None)
        duration_ms = round((time.perf_counter() - start) * 1000, 1) if start else None
        self._emit(
            {
                "event": "span_end",
                "span_id": key,
                "duration_ms": duration_ms,
                "outputs": _truncate(outputs),
                "error": error,
            }
        )

    def on_chain_start(self, serialized, inputs, *, run_id, **kwargs):  # noqa: ANN001
        name = (serialized or {}).get("name") or kwargs.get("name") or "chain"
        self._start(run_id, name, "chain", inputs)

    def on_chain_end(self, outputs, *, run_id, **kwargs):  # noqa: ANN001
        self._end(run_id, outputs)

    def on_chain_error(self, error, *, run_id, **kwargs):  # noqa: ANN001
        self._end(run_id, None, error=repr(error))

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):  # noqa: ANN001
        name = (serialized or {}).get("name") or "chat_model"
        rendered = []
        for batch in messages:
            for m in batch:
                rendered.append(
                    {"role": getattr(m, "type", "?"), "content": getattr(m, "content", "")}
                )
        self._start(run_id, name, "llm", rendered)

    def on_llm_end(self, response, *, run_id, **kwargs):  # noqa: ANN001
        generations = getattr(response, "generations", None) or []
        text = None
        tool_calls = None
        try:
            msg = generations[0][0].message
            text = msg.content
            tool_calls = getattr(msg, "tool_calls", None) or None
        except Exception:
            text = getattr(response, "generations", None)
        usage = getattr(getattr(response, "llm_output", None), "get", lambda *_: None)(
            "token_usage"
        )
        self._end(run_id, {"text": text, "tool_calls": tool_calls, "usage": usage})

    def on_llm_error(self, error, *, run_id, **kwargs):  # noqa: ANN001
        self._end(run_id, None, error=repr(error))

    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kwargs):  # noqa: ANN001
        name = (serialized or {}).get("name") or kwargs.get("name") or "tool"
        self._start(run_id, name, "tool", inputs if inputs is not None else input_str)

    def on_tool_end(self, output, *, run_id, **kwargs):  # noqa: ANN001
        self._end(run_id, output)

    def on_tool_error(self, error, *, run_id, **kwargs):  # noqa: ANN001
        self._end(run_id, None, error=repr(error))


def trace_path(run_id: str) -> Path:
    return TRACES_DIR / f"{run_id}.jsonl"


def load_trace(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    lines = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            lines.append(json.loads(line))
    return lines
