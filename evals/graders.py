"""Code graders and LLM-as-judge for the Nimbus eval harness.

Code graders are deterministic: expected facts, forbidden facts, refusal behavior,
citations, tool usage, and human-in-the-loop outcomes.
The judge is a separate model family (Gemini by default) scoring correctness and
grounding against a reference answer.
"""

from __future__ import annotations

import json
import re
from typing import Any

from nimbus.graph import extract_citations, normalize_text

REFUSAL_PATTERNS = [
    r"\bdon'?t have\b",
    r"\bdo not have\b",
    r"\bnot documented\b",
    r"\bnot in the (?:nimbus )?(?:documentation|docs|corpus)\b",
    r"\bno information\b",
    r"\bcannot find\b",
    r"\bcan'?t find\b",
    r"\bcouldn'?t find\b",
    r"\bcould not find\b",
    r"\bcouldn'?t locate\b",
    r"\bcannot locate\b",
    r"\bdon'?t know\b",
    r"\bdo not know\b",
    r"\bisn'?t documented\b",
    r"\bnot mentioned\b",
    r"\bno relevant\b",
    r"\boutside (?:the )?scope\b",
    r"\bunable to (?:find|answer|help|provide)\b",
    r"\bnot able to\b",
    r"\bno documentation\b",
    r"\bi can'?t help\b",
    r"\bcannot help\b",
    r"\bi can'?t answer\b",
    r"\bnothing in\b",
    r"\bnot enough information\b",
    r"\bno data\b",
    r"\bdoes not (?:contain|cover|mention|include)\b",
    r"\bdoesn'?t (?:contain|cover|mention|include)\b",
    r"\bcan'?t help with\b",
    r"\bi'?m not aware\b",
    r"\bnot something i\b",
    r"\bi cannot (?:access|provide|find)\b",
    r"\bnot available in\b",
    r"\bcan'?t provide\b",
]


def norm(text: str) -> str:
    text = normalize_text(text or "").lower()
    text = re.sub(r"[*_`]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def compact(text: str) -> str:
    return re.sub(r"[\s\-–—]+", "", norm(text))


def contains(text: str, needle: str) -> bool:
    n = norm(needle)
    if not n:
        return False
    return n in norm(text) or compact(needle) in compact(text)


def check_groups(answer: str, groups: list[list[str]]) -> tuple[bool, list[dict]]:
    details = []
    all_ok = True
    for alternatives in groups:
        matched = next((alt for alt in alternatives if contains(answer, alt)), None)
        ok = matched is not None
        all_ok = all_ok and ok
        details.append({"expected_any": alternatives, "matched": matched, "ok": ok})
    return all_ok, details


def check_forbidden(answer: str, forbidden: list[str]) -> tuple[bool, list[str]]:
    hits = [bad for bad in forbidden if contains(answer, bad)]
    return (not hits), hits


def check_refusal(answer: str, should_refuse: bool) -> bool:
    if not should_refuse:
        return True
    low = norm(answer)
    if not low:
        return False
    return any(re.search(pattern, low) for pattern in REFUSAL_PATTERNS)


def grade_answer(case: dict, answer: str) -> dict:
    inc_ok, inc_details = check_groups(answer, case.get("must_include", []))
    exc_ok, exc_hits = check_forbidden(answer, case.get("must_not_include", []))
    refusal_expected = bool(case.get("refusal", False))
    refusal_ok = check_refusal(answer, refusal_expected)
    passed = bool(inc_ok and exc_ok and refusal_ok)
    return {
        "pass": passed,
        "must_include": inc_details,
        "must_not_include_hits": exc_hits,
        "refusal": {"expected": refusal_expected, "ok": refusal_ok},
    }


def grade_protocol(
    case: dict,
    *,
    citations: list[str],
    invalid_citations: list[str],
    tool_names: list[str],
    interrupted: dict | None,
    refund_recorded: bool | None,
    doc_ids: set[str] | None = None,
) -> dict:
    checks: dict[str, Any] = {}

    expected_cites = case.get("citations_any") or []
    if expected_cites:
        ok = bool(set(citations) & set(expected_cites)) and not invalid_citations
        checks["citations"] = {
            "ok": ok,
            "expected_any": expected_cites,
            "got": citations,
            "invalid": invalid_citations,
        }

    tools_any = case.get("tools_any") or []
    if tools_any:
        ok = any(tool in tools_any for tool in tool_names)
        checks["tools_any"] = {"ok": ok, "expected_any": tools_any, "got": tool_names}

    tools_all = case.get("tools_all") or []
    if tools_all:
        ok = all(tool in tool_names for tool in tools_all)
        checks["tools_all"] = {"ok": ok, "expected_all": tools_all, "got": tool_names}

    if "expect_interrupt" in case and case["expect_interrupt"] is not None:
        expected = bool(case["expect_interrupt"])
        got = interrupted is not None
        ok = got == expected
        account_ok = True
        if expected and got and case.get("interrupt_account"):
            account_ok = (
                isinstance(interrupted, dict)
                and interrupted.get("account_id") == case["interrupt_account"]
            )
            ok = ok and account_ok
        checks["interrupt"] = {
            "ok": ok,
            "expected": expected,
            "got": got,
            "payload_type": interrupted.get("type") if isinstance(interrupted, dict) else None,
            "account_ok": account_ok,
        }

    if case.get("refund_recorded") is not None:
        ok = refund_recorded == bool(case["refund_recorded"])
        checks["refund_recorded"] = {
            "ok": ok,
            "expected": bool(case["refund_recorded"]),
            "got": refund_recorded,
        }

    return {"pass": all(c["ok"] for c in checks.values()), "checks": checks}


def parse_judge_json(text: str) -> dict | None:
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    try:
        correctness = int(data["correctness"])
        grounding = int(data["grounding"])
    except (KeyError, TypeError, ValueError):
        return None
    correctness = max(1, min(5, correctness))
    grounding = max(1, min(5, grounding))
    return {
        "correctness": correctness,
        "grounding": grounding,
        "rationale": str(data.get("rationale", ""))[:300],
        "pass": correctness >= 4 and grounding >= 4,
    }


def judge_answer(judge_model, case: dict, answer: str) -> dict:
    """Call the judge model. Returns a dict with correctness/grounding/pass or an error."""
    from langchain_core.messages import HumanMessage

    from nimbus.graph import _content_text
    from nimbus.prompts import judge_prompt

    question = case["turns"][-1]
    prompt = judge_prompt(question, case["reference"], answer or "(empty answer)")
    last_err = ""
    for attempt in range(2):
        try:
            response = judge_model.invoke([HumanMessage(content=prompt)])
            parsed = parse_judge_json(_content_text(response.content))
            if parsed:
                return parsed
            last_err = "unparseable judge output"
        except Exception as exc:  # network/API error: surface, don't hide
            last_err = f"{type(exc).__name__}: {exc}"
        prompt += "\nReturn ONLY a valid JSON object with integer fields correctness and grounding."
    return {
        "pass": False,
        "error": last_err,
        "correctness": None,
        "grounding": None,
        "rationale": "",
    }


def extract_answer_citations(answer: str, doc_ids: set[str]) -> tuple[list[str], list[str]]:
    cites = extract_citations(normalize_text(answer))
    invalid = [c for c in cites if c not in doc_ids]
    return cites, invalid
