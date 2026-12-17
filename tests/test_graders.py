from __future__ import annotations

from pathlib import Path

from evals.graders import (
    check_refusal,
    extract_answer_citations,
    grade_answer,
    grade_protocol,
    parse_judge_json,
)
from evals.run_evals import aggregate, load_cases
from nimbus.graph import extract_citations, normalize_text

CASES_PATH = Path(__file__).resolve().parents[1] / "evals" / "cases.jsonl"


def test_extract_citations_ascii_and_fullwidth():
    text = "Team has 2 TB [plans § Team]. See also 【security】."
    text = normalize_text(text)
    assert extract_citations(text) == ["plans", "security"]


def test_normalize_text_unicode():
    assert normalize_text("2027\u201101\u201115\u00a0ok") == "2027-01-15 ok"


def test_grade_answer_groups_and_forbidden():
    case = {
        "must_include": [["2 tb", "2000 gb"]],
        "must_not_include": ["100 gb"],
        "refusal": False,
    }
    ok = grade_answer(case, "The Team plan includes 2\u00a0TB pooled storage.")
    assert ok["pass"] is True
    bad = grade_answer(case, "The Team plan includes 100 GB.")
    assert bad["pass"] is False


def test_refusal_detection():
    assert check_refusal("I do not have that information in the Nimbus documentation.", True)
    assert check_refusal("I'm not sure; I can't help with weather.", True)
    assert not check_refusal("The CEO lives at 1 Main Street.", True)
    assert check_refusal("Anything", False)


def test_grade_protocol_citations_tools_and_hitl():
    case = {
        "citations_any": ["plans"],
        "tools_any": ["search_docs"],
        "expect_interrupt": True,
        "interrupt_account": "ACC-3310",
        "refund_recorded": True,
    }
    payload = {"type": "refund_approval", "account_id": "ACC-3310", "amount": 16.0}
    res = grade_protocol(
        case,
        citations=["plans"],
        invalid_citations=[],
        tool_names=["search_docs", "request_refund"],
        interrupted=payload,
        refund_recorded=True,
    )
    assert res["pass"] is True

    bad = grade_protocol(
        case,
        citations=[],
        invalid_citations=["fake-doc"],
        tool_names=[],
        interrupted=None,
        refund_recorded=False,
    )
    assert bad["pass"] is False


def test_parse_judge_json():
    parsed = parse_judge_json('{"correctness": 5, "grounding": 4, "rationale": "ok"}')
    assert parsed["pass"] is True
    assert parse_judge_json("not json") is None
    assert parse_judge_json('{"correctness": 99, "grounding": -1}')["correctness"] == 5
    assert parse_judge_json('{"correctness": 99, "grounding": -1}')["grounding"] == 1


def test_cases_dataset_shape():
    cases = load_cases(CASES_PATH)
    assert len(cases) == 24
    assert len({c["id"] for c in cases}) == 24
    for case in cases:
        assert case["turns"], case["id"]
        assert case["reference"], case["id"]
        assert case["category"] in {"rag", "tool", "multi_hop", "refusal", "memory", "refund_hitl"}
    counts = {}
    for c in cases:
        counts[c["category"]] = counts.get(c["category"], 0) + 1
    assert counts == {
        "rag": 6,
        "tool": 4,
        "multi_hop": 4,
        "refusal": 4,
        "memory": 3,
        "refund_hitl": 3,
    }


def test_extract_answer_citations_flags_unknown_docs():
    cites, invalid = extract_answer_citations("[plans § Team] [made-up]", {"plans"})
    assert cites == ["plans", "made-up"]
    assert invalid == ["made-up"]


def test_aggregate_counts():
    cases = load_cases(CASES_PATH)[:2]
    results = [
        {
            "id": c["id"],
            "category": c["category"],
            "passes": {"answer": True, "protocol": False, "judge": True, "e2e": False},
            "judge": {"correctness": 5, "grounding": 5, "pass": True},
            "protocol_grade": {"checks": {}},
            "latency_ms": 100.0,
        }
        for c in cases
    ]
    agg = aggregate(results, cases)
    assert agg["n_cases"] == 2
    assert agg["answer_pass_rate"] == 1.0
    assert agg["protocol_pass_rate"] == 0.0
    assert agg["mean_judge_correctness"] == 5.0
