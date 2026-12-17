from __future__ import annotations

from langchain_core.messages import ToolMessage

from evals.graders import check_refusal
from nimbus.graph import normalize_text, repair_numeric_citations
from nimbus.retrieval import ImprovedRetriever, format_passages


def test_repair_numeric_citations_uses_passage_map():
    hits = ImprovedRetriever().search("How much storage does the Team plan include?")
    tool_out = format_passages(hits)
    tool_msg = ToolMessage(content=tool_out, tool_call_id="call-1", name="search_docs")
    answer = "The Team plan includes 2 TB 【1 § Team】. [2] also relevant."
    repaired = repair_numeric_citations(answer, [tool_msg])
    assert "[plans § Team]" in repaired or "[storage-and-limits" in repaired
    assert "【" not in repaired


def test_repair_numeric_citations_leaves_ascii_citations():
    messages = [
        ToolMessage(
            content="PASSAGE 1 — doc_id=plans | section=Team | score=4.0",
            tool_call_id="c",
            name="search_docs",
        )
    ]
    answer = "2 TB [plans § Team]."
    assert repair_numeric_citations(answer, messages) == answer


def test_normalize_text_curly_quotes_and_refusal():
    raw = "I\u2019m sorry, but I don\u2019t have that information in the Nimbus documentation."
    assert check_refusal(raw, True)
    assert "'" in normalize_text(raw)
