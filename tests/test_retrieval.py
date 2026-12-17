from __future__ import annotations

from nimbus.retrieval import (
    BaselineRetriever,
    ImprovedRetriever,
    format_passages,
    load_documents,
    naive_chunks,
    section_chunks,
    tokenize,
)


def test_corpus_loads_twelve_docs():
    docs = load_documents()
    assert len(docs) == 12
    assert {d for d, _ in docs} >= {"plans", "billing-and-refunds", "security", "api"}


def test_section_chunks_keep_headings_and_team_storage():
    chunks = section_chunks(load_documents())
    assert len(chunks) > 30
    team = next(c for c in chunks if c.doc_id == "plans" and c.section == "Team")
    assert "2 TB pooled" in team.text
    assert team.citation() == "plans § Team"


def test_naive_chunks_ignore_structure():
    chunks = naive_chunks(load_documents(), size=600, overlap=100)
    assert all(c.section == "chunk" for c in chunks)
    assert all(len(c.text) <= 600 for c in chunks)


def test_tokenize_strips_plurals_and_suffixes():
    assert tokenize("plans included") == ["plan", "includ"]
    assert tokenize("How much storage does the Team plan include?") == [
        "much",
        "storag",
        "team",
        "plan",
        "includ",
    ]


def test_improved_retrieval_ranks_team_storage():
    r = ImprovedRetriever()
    hits = r.search("How much storage does the Team plan include?")
    pairs = [(h.chunk.doc_id, h.chunk.section) for h in hits]
    assert ("plans", "Team") in pairs
    assert all(h.score >= 1.0 for h in hits)


def test_improved_retrieval_returns_nothing_for_out_of_corpus():
    r = ImprovedRetriever()
    assert r.search("What is the home address of the CEO?") == []


def test_baseline_retrieval_uses_top_three():
    r = BaselineRetriever()
    hits = r.search("How much storage does the Team plan include?")
    assert 1 <= len(hits) <= 3


def test_format_passages_empty():
    assert format_passages([]) == "No relevant documents found."
