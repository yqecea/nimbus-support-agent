"""LangGraph agent: query rewrite -> tool-calling agent -> citation finalize.

Checkpointer-backed memory (thread_id), three tools, and a human-in-the-loop
approval gate inside the refund tool.
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, interrupt  # noqa: F401  (re-exported for callers)

from .config import as_of_date
from .config import db_path as default_db_path
from .db import init_db
from .llm import make_chat_model
from .prompts import REWRITE_PROMPT, agent_system_prompt
from .retrieval import ImprovedRetriever, load_documents
from .tools import make_tools
from .tracing import LocalTraceCallback, enable_langsmith_if_configured, trace_path

CITATION_RE = re.compile(r"[\[【]([a-z][a-z0-9-]+)(?:\s*§\s*[^\]】]+)?[\]】]")
_PASSAGE_LINE_RE = re.compile(r"PASSAGE (\d+) — doc_id=([a-z0-9-]+) \| section=([^\n|]+)")
_NUMERIC_CITE_RE = re.compile(r"[\[【]\s*(\d+)(?:\s*§\s*([^\]】]+))?\s*[\]】]")


def repair_numeric_citations(answer: str, messages: list[Any]) -> str:
    """Deterministically rewrite [1]/【1】 style citations to [doc_id § section].

    The mapping comes from the actual search_docs tool output in the same thread, so a repaired
    citation still points at a real retrieved document. Non-numeric citations are untouched.
    """
    passage_map: dict[int, tuple[str, str]] = {}
    for message in messages:
        if isinstance(message, ToolMessage):
            content = _content_text(message.content)
            for number, doc_id, section in _PASSAGE_LINE_RE.findall(content):
                passage_map[int(number)] = (doc_id, section.strip())
    if not passage_map:
        return normalize_text(answer)

    def _replace(match: re.Match) -> str:
        index = int(match.group(1))
        if index not in passage_map:
            return match.group(0)
        doc_id, mapped_section = passage_map[index]
        section = (match.group(2) or "").strip() or mapped_section
        return f"[{doc_id} § {section}]"

    return _NUMERIC_CITE_RE.sub(_replace, normalize_text(answer))


def normalize_text(text: str) -> str:
    """Normalize model output for graders: curly quotes, unicode hyphens/nbsp, citation brackets."""
    text = text or ""
    for ch in ("\u2011", "\u2013", "\u2014", "\u2212"):
        text = text.replace(ch, "-")
    for ch in ("\u2019", "\u2018"):
        text = text.replace(ch, "'")
    for ch in ("\u201c", "\u201d"):
        text = text.replace(ch, '"')
    text = text.replace("\u00a0", " ")
    text = text.replace("【", "[").replace("】", "]")
    return text


def extract_citations(text: str) -> list[str]:
    seen: list[str] = []
    for match in CITATION_RE.finditer(text or ""):
        doc_id = match.group(1)
        if doc_id not in seen:
            seen.append(doc_id)
    return seen


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(parts)
    return str(content or "")


class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    standalone_query: str
    citations: list[str]
    invalid_citations: list[str]


@dataclass
class RunResult:
    answer: str
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    interrupted: dict | None = None
    messages: list[Any] = field(default_factory=list)
    trace_file: str | None = None
    latency_ms: float = 0.0
    thread_id: str = "default"

    @property
    def tool_names(self) -> list[str]:
        return [tc["name"] for tc in self.tool_calls]


class NimbusAgent:
    """Compiled LangGraph agent with checkpointer memory and HITL refund approval."""

    def __init__(
        self,
        *,
        db_path: Path | None = None,
        retriever: ImprovedRetriever | None = None,
        model=None,
        checkpointer=None,
        as_of=None,
    ) -> None:
        self.db_path = init_db(Path(db_path) if db_path else default_db_path())
        self.retriever = retriever or ImprovedRetriever()
        self.model = model or make_chat_model()
        self.as_of = as_of or as_of_date()
        self.doc_ids = {doc_id for doc_id, _ in load_documents()}
        self.tools = make_tools(self.retriever, self.db_path, self.as_of)
        self.checkpointer = checkpointer or InMemorySaver()
        self._graph = self._build()
        enable_langsmith_if_configured()

    def _build(self):
        builder = StateGraph(AgentState)
        builder.add_node("rewrite", self._rewrite)
        builder.add_node("agent", self._agent)
        builder.add_node("tools", ToolNode(self.tools, handle_tool_errors=True))
        builder.add_node("finalize", self._finalize)
        builder.add_edge(START, "rewrite")
        builder.add_edge("rewrite", "agent")
        builder.add_conditional_edges(
            "agent", self._route_after_agent, {"tools": "tools", "finalize": "finalize"}
        )
        builder.add_edge("tools", "agent")
        builder.add_edge("finalize", END)
        return builder.compile(checkpointer=self.checkpointer)

    def _rewrite(self, state: AgentState, config) -> dict:
        messages = state.get("messages", [])
        last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        question = _content_text(last_human.content) if last_human else ""
        prior = []
        for m in messages:
            if m is last_human:
                continue
            role = getattr(m, "type", "message")
            text = _content_text(getattr(m, "content", ""))
            if text:
                prior.append(f"{role}: {text}")
        if not prior:
            return {"standalone_query": question.strip()}
        history = "\n".join(prior[-6:])
        prompt = REWRITE_PROMPT.format(history=history, question=question)
        response = self.model.invoke([HumanMessage(content=prompt)], config)
        rewritten = _content_text(response.content).strip().strip('"').strip()
        if not rewritten or len(rewritten) > 400:
            rewritten = question.strip()
        return {"standalone_query": rewritten}

    def _agent(self, state: AgentState, config) -> dict:
        messages = state.get("messages", [])
        prompt: list[Any] = [SystemMessage(content=agent_system_prompt(self.as_of)), *messages]
        standalone = state.get("standalone_query", "")
        last_human = next((m for m in reversed(messages) if isinstance(m, HumanMessage)), None)
        last_text = _content_text(last_human.content) if last_human else ""
        if standalone and standalone != last_text:
            prompt.append(
                SystemMessage(
                    content=f"Resolved standalone query for the latest user message: {standalone}"
                )
            )
        llm_with_tools = self.model.bind_tools(self.tools)
        response = llm_with_tools.invoke(prompt, config)
        return {"messages": [response]}

    def _route_after_agent(self, state: AgentState) -> str:
        messages = state.get("messages", [])
        last = messages[-1] if messages else None
        if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
            return "tools"
        return "finalize"

    def _finalize(self, state: AgentState) -> dict:
        messages = state.get("messages", [])
        last_ai = next(
            (
                m
                for m in reversed(messages)
                if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None)
            ),
            None,
        )
        raw_answer = _content_text(last_ai.content) if last_ai else ""
        answer = repair_numeric_citations(raw_answer, messages)
        citations = extract_citations(answer)
        invalid = [c for c in citations if c not in self.doc_ids]
        update: dict[str, Any] = {"citations": citations, "invalid_citations": invalid}
        if last_ai is not None and answer != raw_answer:
            update["messages"] = [AIMessage(content=answer, id=last_ai.id)]
        return update

    # ------------------------------------------------------------------ public API

    def _run_config(
        self, thread_id: str, trace: bool, run_id: str | None
    ) -> tuple[dict, str | None]:
        config: dict[str, Any] = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 14,
        }
        trace_file = None
        if trace:
            run_id = run_id or f"{thread_id}-{uuid.uuid4().hex[:8]}"
            path = trace_path(run_id)
            config["callbacks"] = [LocalTraceCallback(path, run_id=run_id)]
            trace_file = str(path)
        return config, trace_file

    def _to_result(
        self, state: dict, *, thread_id: str, latency_ms: float, trace_file: str | None
    ) -> RunResult:
        messages = state.get("messages", [])
        last_ai = next(
            (
                m
                for m in reversed(messages)
                if isinstance(m, AIMessage)
                and not getattr(m, "tool_calls", None)
                and _content_text(m.content)
            ),
            None,
        )
        answer = _content_text(last_ai.content) if last_ai else ""
        if not state.get("citations") and answer:
            citations = extract_citations(normalize_text(answer))
            invalid = [c for c in citations if c not in self.doc_ids]
        else:
            citations = state.get("citations", [])
            invalid = state.get("invalid_citations", [])
        tool_calls = []
        for m in messages:
            if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
                for tc in m.tool_calls:
                    tool_calls.append({"name": tc.get("name"), "args": tc.get("args", {})})
        interrupted = None
        raw_interrupts = state.get("__interrupt__")
        if raw_interrupts:
            first = raw_interrupts[0]
            interrupted = getattr(first, "value", first)
        return RunResult(
            answer=answer,
            citations=citations,
            invalid_citations=invalid,
            tool_calls=tool_calls,
            interrupted=interrupted,
            messages=messages,
            trace_file=trace_file,
            latency_ms=latency_ms,
            thread_id=thread_id,
        )

    def ask(
        self,
        question: str,
        *,
        thread_id: str = "default",
        trace: bool = False,
        run_id: str | None = None,
    ) -> RunResult:
        config, trace_file = self._run_config(thread_id, trace, run_id)
        started = time.perf_counter()
        state = self._graph.invoke({"messages": [HumanMessage(content=question)]}, config)
        elapsed = (time.perf_counter() - started) * 1000
        return self._to_result(
            state, thread_id=thread_id, latency_ms=elapsed, trace_file=trace_file
        )

    def resume(
        self,
        thread_id: str,
        decision: dict,
        *,
        trace: bool = False,
        run_id: str | None = None,
    ) -> RunResult:
        config, trace_file = self._run_config(thread_id, trace, run_id)
        started = time.perf_counter()
        state = self._graph.invoke(Command(resume=decision), config)
        elapsed = (time.perf_counter() - started) * 1000
        return self._to_result(
            state, thread_id=thread_id, latency_ms=elapsed, trace_file=trace_file
        )

    def pending_interrupt(self, thread_id: str) -> dict | None:
        snapshot = self._graph.get_state({"configurable": {"thread_id": thread_id}})
        interrupts = getattr(snapshot, "interrupts", None) or ()
        if not interrupts:
            return None
        first = interrupts[0]
        return getattr(first, "value", first)

    def new_thread(self) -> str:
        return f"thread-{uuid.uuid4().hex[:10]}"
