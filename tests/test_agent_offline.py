from __future__ import annotations

from datetime import date

from langchain_core.messages import AIMessage

from nimbus.db import init_db, list_refunds
from nimbus.graph import NimbusAgent


class _BoundFake:
    def __init__(self, parent: FakeModel) -> None:
        self.parent = parent

    def invoke(self, messages, config=None):
        return self.parent.agent_responses.pop(0)


class FakeModel:
    """Deterministic chat model stub: separate queues for rewrite calls and agent calls."""

    def __init__(self, agent_responses=None, plain_responses=None) -> None:
        self.agent_responses = list(agent_responses or [])
        self.plain_responses = list(plain_responses or [])
        self.seen_agent_prompts = []

    def bind_tools(self, tools):
        return _BoundFake(self)

    def invoke(self, messages, config=None):
        return self.plain_responses.pop(0)


def _tool_call(name: str, args: dict, call_id: str = "call-1") -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}]
    )


def _agent(tmp_path, responses, plain_responses=None) -> tuple[NimbusAgent, object]:
    db = init_db(tmp_path / "test.sqlite", force=True)
    model = FakeModel(agent_responses=responses, plain_responses=plain_responses)
    agent = NimbusAgent(db_path=db, model=model, as_of=date(2026, 12, 17))
    return agent, db


def test_rag_flow_with_citations_offline(tmp_path):
    agent, _ = _agent(
        tmp_path,
        [
            _tool_call("search_docs", {"query": "Team plan storage"}),
            AIMessage(content="The Team plan includes 2 TB pooled storage [plans § Team]."),
        ],
    )
    res = agent.ask("How much storage does the Team plan include?", thread_id="t-rag")
    assert "2 TB" in res.answer
    assert res.citations == ["plans"]
    assert res.invalid_citations == []
    assert res.tool_names == ["search_docs"]
    assert res.interrupted is None


def test_refund_requires_approval_then_records(tmp_path):
    agent, db = _agent(
        tmp_path,
        [
            _tool_call("request_refund", {"account_id": "ACC-3310", "reason": "no longer needed"}),
            AIMessage(
                content=(
                    "The $16 refund for ACC-3310 was approved and issued "
                    "[billing-and-refunds § Refund policy]."
                )
            ),
        ],
    )
    res = agent.ask(
        "Account ACC-3310 wants a refund for its most recent charge.", thread_id="t-approve"
    )
    assert res.interrupted is not None
    assert res.interrupted["type"] == "refund_approval"
    assert res.interrupted["account_id"] == "ACC-3310"
    assert res.interrupted["amount"] == 16.0
    assert list_refunds(db, "ACC-3310") == []

    resumed = agent.resume("t-approve", {"approved": True})
    assert "approved" in resumed.answer.lower()
    assert resumed.interrupted is None
    rows = list_refunds(db, "ACC-3310")
    assert len(rows) == 1
    assert rows[0]["amount"] == 16.0


def test_refund_rejection_records_nothing(tmp_path):
    agent, db = _agent(
        tmp_path,
        [
            _tool_call("request_refund", {"account_id": "ACC-1042", "reason": "cancel"}),
            AIMessage(
                content="The refund request was rejected by the reviewer; no refund was issued."
            ),
        ],
    )
    res = agent.ask("Please start a refund for ACC-1042.", thread_id="t-reject")
    assert res.interrupted is not None
    resumed = agent.resume("t-reject", {"approved": False})
    assert "reject" in resumed.answer.lower()
    assert list_refunds(db, "ACC-1042") == []


def test_ineligible_refund_does_not_interrupt(tmp_path):
    agent, db = _agent(
        tmp_path,
        [
            _tool_call("request_refund", {"account_id": "ACC-5001", "reason": "free plan"}),
            AIMessage(
                content=(
                    "ACC-5001 is on the Free plan with no charges on record, so it is not "
                    "eligible for a refund."
                )
            ),
        ],
    )
    res = agent.ask("Can ACC-5001 get a refund?", thread_id="t-free")
    assert res.interrupted is None
    assert "not eligible" in res.answer.lower()
    assert list_refunds(db, "ACC-5001") == []


def test_memory_keeps_thread_state_and_rewrites_followup(tmp_path):
    agent, _ = _agent(
        tmp_path,
        [
            _tool_call("lookup_account", {"account_id": "ACC-1042"}),
            AIMessage(content="ACC-1042 is on the Team plan."),
            AIMessage(content="It renews on 2027-01-15."),
        ],
        plain_responses=[AIMessage(content="When does account ACC-1042 renew?")],
    )
    first = agent.ask("What plan is account ACC-1042 on?", thread_id="t-mem")
    assert "Team" in first.answer
    second = agent.ask("And when does it renew?", thread_id="t-mem")
    assert "2027-01-15" in second.answer
    # tool_calls reflects the whole thread (enables evaluator to aggregate across turns)
    assert second.tool_names == ["lookup_account"]
    assert len(second.messages) >= 5


def test_checkpointer_isolates_threads(tmp_path):
    agent, _ = _agent(
        tmp_path,
        [
            AIMessage(content="Answer for thread A."),
            AIMessage(content="Answer for thread B."),
        ],
    )
    a = agent.ask("Hello from A", thread_id="thread-a")
    b = agent.ask("Hello from B", thread_id="thread-b")
    assert a.answer != b.answer
    assert len(a.messages) == 2
    assert len(b.messages) == 2
