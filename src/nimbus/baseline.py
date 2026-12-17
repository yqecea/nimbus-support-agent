"""Baseline: one LLM call over naive fixed-size BM25 chunks, no tools, no memory."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage

from .graph import _content_text
from .llm import make_chat_model
from .prompts import baseline_prompt
from .retrieval import BaselineRetriever


@dataclass
class BaselineResult:
    answer: str
    citations: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    interrupted: dict | None = None
    latency_ms: float = 0.0

    @property
    def tool_names(self) -> list[str]:
        return []


class BaselineAgent:
    def __init__(self, *, retriever: BaselineRetriever | None = None, model=None) -> None:
        self.retriever = retriever or BaselineRetriever()
        self.model = model or make_chat_model()

    def ask(
        self, question: str, *, thread_id: str = "baseline", trace: bool = False, run_id=None
    ) -> BaselineResult:
        started = time.perf_counter()
        hits = self.retriever.search(question)
        response = self.model.invoke([HumanMessage(content=baseline_prompt(question, hits))])
        elapsed = (time.perf_counter() - started) * 1000
        content = _content_text(response.content)
        return BaselineResult(answer=content.strip(), latency_ms=elapsed)
