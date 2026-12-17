"""Streamlit demo for the Nimbus support agent.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import uuid

import streamlit as st

from nimbus.config import db_path
from nimbus.db import init_db
from nimbus.graph import NimbusAgent
from nimbus.tracing import enable_langsmith_if_configured

st.set_page_config(page_title="Nimbus Support Agent", page_icon="☁️", layout="centered")


@st.cache_resource(show_spinner=False)
def get_agent() -> NimbusAgent:
    enable_langsmith_if_configured()
    path = init_db(db_path())
    return NimbusAgent(db_path=path)


def render_citations(citations: list[str], invalid: list[str]) -> None:
    if citations:
        st.caption("Sources: " + ", ".join(f"`{c}`" for c in citations))
    if invalid:
        st.warning("Unrecognized citation ids: " + ", ".join(invalid))


def render_tools(tool_calls: list[dict]) -> None:
    if not tool_calls:
        return
    with st.expander("Tool calls"):
        for call in tool_calls:
            st.code(f"{call['name']}({call['args']})", language="python")


st.title("Nimbus Support Agent")
st.caption(
    "LangGraph agent: RAG over a 12-document corpus, SQL account lookups, human-approved refunds, "
    "and checkpointer memory. The product and data are fictional; answers use a live LLM."
)

agent = get_agent()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"demo-{uuid.uuid4().hex[:10]}"
if "history" not in st.session_state:
    st.session_state.history = []
if "pending" not in st.session_state:
    st.session_state.pending = None

with st.sidebar:
    st.subheader("Try asking")
    examples = [
        "How much storage does the Team plan include?",
        "What plan is ACC-1042 on and when does it renew?",
        "Does the Pro plan support SAML SSO?",
        "Account ACC-3310 wants a refund for its most recent charge. Please start a refund.",
        "What is the CEO's home address?",
    ]
    for example in examples:
        if st.button(example, use_container_width=True):
            st.session_state.queued = example
    st.divider()
    st.caption(f"Thread: `{st.session_state.thread_id}`")
    if st.button("New conversation", use_container_width=True):
        st.session_state.thread_id = f"demo-{uuid.uuid4().hex[:10]}"
        st.session_state.history = []
        st.session_state.pending = None
        st.rerun()
    st.caption(
        "Refund approvals pause the graph with LangGraph `interrupt()`. "
        "Nothing is refunded until you approve."
    )

for message in st.session_state.history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_citations(message.get("citations", []), message.get("invalid", []))
            render_tools(message.get("tools", []))

if st.session_state.pending:
    pending = st.session_state.pending
    st.warning("Human approval required before issuing this refund.")
    st.json(pending["payload"])
    col_a, col_b = st.columns(2)
    if col_a.button("Approve refund", type="primary", use_container_width=True):
        result = agent.resume(st.session_state.thread_id, {"approved": True})
        st.session_state.pending = None
        st.session_state.history.append(
            {
                "role": "assistant",
                "content": result.answer or "(no answer)",
                "citations": result.citations,
                "invalid": result.invalid_citations,
                "tools": result.tool_calls,
            }
        )
        st.rerun()
    if col_b.button("Reject refund", use_container_width=True):
        result = agent.resume(st.session_state.thread_id, {"approved": False})
        st.session_state.pending = None
        st.session_state.history.append(
            {
                "role": "assistant",
                "content": result.answer or "(no answer)",
                "citations": result.citations,
                "invalid": result.invalid_citations,
                "tools": result.tool_calls,
            }
        )
        st.rerun()

prompt = st.chat_input("Ask about Nimbus plans, policies, or an account (try ACC-1042)")
if "queued" in st.session_state and st.session_state.queued:
    prompt = st.session_state.queued
    st.session_state.queued = None

if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            result = agent.ask(prompt, thread_id=st.session_state.thread_id)
        if result.interrupted:
            st.session_state.pending = {"payload": result.interrupted}
            st.session_state.history.append(
                {
                    "role": "assistant",
                    "content": "This refund needs human approval before it can be issued.",
                    "citations": [],
                    "invalid": [],
                    "tools": result.tool_calls,
                }
            )
            st.rerun()
        else:
            st.markdown(result.answer or "(no answer)")
            render_citations(result.citations, result.invalid_citations)
            render_tools(result.tool_calls)
            st.session_state.history.append(
                {
                    "role": "assistant",
                    "content": result.answer or "(no answer)",
                    "citations": result.citations,
                    "invalid": result.invalid_citations,
                    "tools": result.tool_calls,
                }
            )
