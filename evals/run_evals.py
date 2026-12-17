#!/usr/bin/env python3
"""Reproducible eval harness: baseline vs improved agent on 24 cases.

Usage:
    uv run python evals/run_evals.py --system both --out evals/reports/results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))

from graders import (  # noqa: E402
    extract_answer_citations,
    grade_answer,
    grade_protocol,
    judge_answer,
)

from nimbus.baseline import BaselineAgent  # noqa: E402
from nimbus.config import agent_llm_config, as_of_date, judge_llm_config  # noqa: E402
from nimbus.db import list_refunds  # noqa: E402
from nimbus.graph import NimbusAgent  # noqa: E402
from nimbus.llm import make_judge_model  # noqa: E402
from nimbus.retrieval import load_documents  # noqa: E402
from nimbus.tracing import trace_path  # noqa: E402

DEFAULT_CASES = ROOT / "evals" / "cases.jsonl"
DEFAULT_OUT = ROOT / "evals" / "reports" / "results.json"


def load_cases(path: Path) -> list[dict]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            cases.append(json.loads(line))
    return cases


def evaluate_case(
    system: str,
    case: dict,
    agent,
    *,
    db_path: Path | None,
    judge_model,
    do_judge: bool,
    trace_ids: set[str],
    doc_ids: set[str],
) -> dict:
    trace = case["id"] in trace_ids
    run_id = f"eval-{system}-{case['id']}"
    if trace:
        existing = trace_path(run_id)
        if existing.exists():
            existing.unlink()

    refund_account = case.get("refund_account")
    refunds_before = 0
    if db_path and refund_account:
        refunds_before = len(list_refunds(db_path, refund_account))

    total_latency = 0.0
    tool_names: list[str] = []
    interrupted = None
    interrupted_seen = None
    last = None
    approval_applied = None

    if system == "improved":
        thread_id = f"eval-{case['id']}"
        for turn in case["turns"]:
            res = agent.ask(turn, thread_id=thread_id, trace=trace, run_id=run_id)
            total_latency += res.latency_ms
            tool_names += res.tool_names
            last = res
            interrupted = res.interrupted
            if res.interrupted:
                interrupted_seen = res.interrupted
                break
        if interrupted is not None and case.get("approval") is not None:
            approval_applied = case["approval"]
            res = agent.resume(thread_id, case["approval"], trace=trace, run_id=run_id)
            total_latency += res.latency_ms
            tool_names += res.tool_names
            last = res
            interrupted = res.interrupted
        answer = last.answer if last else ""
        citations = last.citations if last else []
        invalid_citations = last.invalid_citations if last else []
    else:
        # Baseline is stateless by design: it only sees the final user message, so we do not
        # spend a model call on earlier turns that it would ignore.
        res = agent.ask(case["turns"][-1], thread_id=f"eval-{case['id']}")
        total_latency += res.latency_ms
        last = res
        answer = last.answer if last else ""
        citations, invalid_citations = extract_answer_citations(answer, doc_ids)

    refund_recorded = None
    if case.get("refund_recorded") is not None and db_path and refund_account:
        refunds_after = len(list_refunds(db_path, refund_account))
        refund_recorded = refunds_after > refunds_before

    answer_grade = grade_answer(case, answer)
    protocol_grade = grade_protocol(
        case,
        citations=citations,
        invalid_citations=invalid_citations,
        tool_names=tool_names,
        interrupted=interrupted_seen,
        refund_recorded=refund_recorded,
        doc_ids=doc_ids,
    )
    judge = judge_answer(judge_model, case, answer) if do_judge else None
    judge_pass = judge["pass"] if judge is not None else True
    e2e_pass = bool(answer_grade["pass"] and protocol_grade["pass"] and judge_pass)

    return {
        "id": case["id"],
        "category": case["category"],
        "turns": case["turns"],
        "answer": answer,
        "citations": citations,
        "invalid_citations": invalid_citations,
        "tool_names": tool_names,
        "interrupted": interrupted_seen,
        "approval_applied": approval_applied,
        "refund_recorded": refund_recorded,
        "latency_ms": round(total_latency, 1),
        "answer_grade": answer_grade,
        "protocol_grade": protocol_grade,
        "judge": judge,
        "passes": {
            "answer": answer_grade["pass"],
            "protocol": protocol_grade["pass"],
            "judge": bool(judge_pass) if judge is not None else None,
            "e2e": e2e_pass,
        },
    }


def _rate(items: list[dict], key: str) -> float:
    if not items:
        return 0.0
    return sum(1 for r in items if r["passes"][key]) / len(items)


def aggregate(results: list[dict], cases: list[dict]) -> dict:
    by_id = {c["id"]: c for c in cases}
    judged = [r for r in results if r.get("judge") and r["judge"].get("correctness") is not None]
    categories: dict[str, dict] = {}
    for cat in sorted({r["category"] for r in results}):
        subset = [r for r in results if r["category"] == cat]
        categories[cat] = {
            "n": len(subset),
            "answer_pass_rate": round(_rate(subset, "answer"), 3),
            "protocol_pass_rate": round(_rate(subset, "protocol"), 3),
            "e2e_pass_rate": round(_rate(subset, "e2e"), 3),
        }

    feature_results: dict[str, list[dict]] = {
        "refusal": [r for r in results if r["category"] == "refusal"],
        "memory": [r for r in results if r["category"] == "memory"],
        "hitl": [r for r in results if r["category"] == "refund_hitl"],
        "tool": [r for r in results if r["category"] in ("tool", "multi_hop")],
        "rag": [r for r in results if r["category"] == "rag"],
    }

    def _protocol_feature(predicate) -> dict:
        subset = [r for r in results if predicate(r, by_id.get(r["id"], {}))]
        if not subset:
            return {"n": 0, "pass_rate": 0.0}
        passed = sum(1 for r in subset if r["passes"]["protocol"] or r["passes"]["answer"])
        # Feature metric uses dedicated checks: recompute from protocol checks when possible.
        return {"n": len(subset), "pass_rate": round(passed / len(subset), 3)}

    citation_cases = [r for r in results if by_id.get(r["id"], {}).get("citations_any")]
    citation_ok = sum(
        1 for r in citation_cases if r["protocol_grade"]["checks"].get("citations", {}).get("ok")
    )
    tool_cases = [
        r
        for r in results
        if by_id.get(r["id"], {}).get("tools_any") or by_id.get(r["id"], {}).get("tools_all")
    ]
    tool_ok = sum(
        1
        for r in tool_cases
        if all(
            v["ok"]
            for k, v in r["protocol_grade"]["checks"].items()
            if k in ("tools_any", "tools_all")
        )
        and any(k in r["protocol_grade"]["checks"] for k in ("tools_any", "tools_all"))
    )

    return {
        "n_cases": len(results),
        "answer_pass_count": sum(1 for r in results if r["passes"]["answer"]),
        "answer_pass_rate": round(_rate(results, "answer"), 3),
        "protocol_pass_count": sum(1 for r in results if r["passes"]["protocol"]),
        "protocol_pass_rate": round(_rate(results, "protocol"), 3),
        "judge_pass_count": sum(1 for r in results if r.get("judge") and r["judge"].get("pass")),
        "judge_pass_rate": round(_rate(results, "judge"), 3),
        "e2e_pass_count": sum(1 for r in results if r["passes"]["e2e"]),
        "e2e_pass_rate": round(_rate(results, "e2e"), 3),
        "mean_judge_correctness": round(
            sum(r["judge"]["correctness"] for r in judged) / len(judged), 3
        )
        if judged
        else None,
        "mean_judge_grounding": round(sum(r["judge"]["grounding"] for r in judged) / len(judged), 3)
        if judged
        else None,
        "category_breakdown": categories,
        "feature_pass_rates": {
            "citation_cases": {
                "n": len(citation_cases),
                "pass_rate": round(citation_ok / len(citation_cases), 3) if citation_cases else 0.0,
            },
            "tool_cases": {
                "n": len(tool_cases),
                "pass_rate": round(tool_ok / len(tool_cases), 3) if tool_cases else 0.0,
            },
            "refusal_answer_rate": round(_rate(feature_results["refusal"], "answer"), 3),
            "memory_e2e_rate": round(_rate(feature_results["memory"], "e2e"), 3),
            "hitl_e2e_rate": round(_rate(feature_results["hitl"], "e2e"), 3),
        },
        "mean_latency_s": round(sum(r["latency_ms"] for r in results) / len(results) / 1000, 3)
        if results
        else 0.0,
        "total_latency_s": round(sum(r["latency_ms"] for r in results) / 1000, 2),
    }


def run_system(
    system: str,
    cases: list[dict],
    *,
    judge_model,
    do_judge: bool,
    trace_ids: set[str],
    sleep_s: float,
    partial_path: Path | None,
) -> list[dict]:
    doc_ids = {doc_id for doc_id, _ in load_documents()}
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"nimbus-eval-{system}-"))
    db_path: Path | None = None
    if system == "improved":
        db_path = tmp_dir / "eval.sqlite"
        agent = NimbusAgent(db_path=db_path)
    else:
        agent = BaselineAgent()

    results: list[dict] = []
    for idx, case in enumerate(cases, start=1):
        result = evaluate_case(
            system,
            case,
            agent,
            db_path=db_path,
            judge_model=judge_model,
            do_judge=do_judge,
            trace_ids=trace_ids,
            doc_ids=doc_ids,
        )
        results.append(result)
        p = result["passes"]
        print(
            f"[{system}] {idx:02d}/{len(cases)} {case['id']:<9} "
            f"answer={'PASS' if p['answer'] else 'FAIL'} "
            f"protocol={'PASS' if p['protocol'] else 'FAIL'} "
            f"judge={'PASS' if p['judge'] else 'FAIL' if p['judge'] is False else 'n/a'} "
            f"e2e={'PASS' if p['e2e'] else 'FAIL'} "
            f"({result['latency_ms'] / 1000:.2f}s)",
            flush=True,
        )
        if partial_path:
            with partial_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(result, ensure_ascii=False) + "\n")
        if sleep_s:
            time.sleep(sleep_s)
    return results


def _config_summary() -> dict:
    meta = {
        "generated_at": datetime.now(UTC).isoformat(),
        "as_of_date": as_of_date().isoformat(),
        "n_cases": None,
    }
    try:
        meta["agent_model"] = agent_llm_config().model
    except Exception:
        meta["agent_model"] = None
    try:
        meta["judge_model"] = judge_llm_config().model
    except Exception:
        meta["judge_model"] = None
    return meta


def rejudge_payload(payload: dict, cases: list[dict], judge_model) -> dict:
    """Re-run only the LLM judge against stored answers (for rubric/reference revisions)."""
    by_id = {c["id"]: c for c in cases}
    for system, block in payload["systems"].items():
        for result in block["cases"]:
            case = by_id[result["id"]]
            judge = judge_answer(judge_model, case, result.get("answer", ""))
            result["judge"] = judge
            result["passes"]["judge"] = bool(judge.get("pass"))
            result["passes"]["e2e"] = bool(
                result["passes"]["answer"]
                and result["passes"]["protocol"]
                and result["passes"]["judge"]
            )
        block["aggregates"] = aggregate(block["cases"], cases)
    payload["meta"]["judge_model"] = judge_llm_config().model
    payload["meta"]["rejudged_at"] = datetime.now(UTC).isoformat()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--system", choices=["baseline", "improved", "both"], default="both")
    parser.add_argument("--limit", type=int, default=0, help="run only the first N cases")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--trace-cases", default="", help="comma-separated case ids to trace")
    parser.add_argument(
        "--sleep", type=float, default=0.4, help="pause between cases (rate limits)"
    )
    parser.add_argument(
        "--rejudge",
        type=Path,
        default=None,
        help="re-run only the LLM judge on stored answers from this results file",
    )
    args = parser.parse_args()

    cases = load_cases(args.cases)
    if args.limit:
        cases = cases[: args.limit]

    if args.rejudge:
        payload = json.loads(args.rejudge.read_text(encoding="utf-8"))
        payload = rejudge_payload(payload, cases, make_judge_model())
        out_path = args.out if args.out != DEFAULT_OUT else args.rejudge
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for system, block in payload["systems"].items():
            agg = block["aggregates"]
            print(
                f"{system}: answer {agg['answer_pass_count']}/{agg['n_cases']} | "
                f"protocol {agg['protocol_pass_count']}/{agg['n_cases']} | "
                f"judge {agg['judge_pass_count']}/{agg['n_cases']} | "
                f"e2e {agg['e2e_pass_count']}/{agg['n_cases']}"
            )
        print(f"saved {out_path}")
        return 0
    trace_ids = {x.strip() for x in args.trace_cases.split(",") if x.strip()}
    systems = ["baseline", "improved"] if args.system == "both" else [args.system]
    judge_model = None if args.no_judge else make_judge_model()

    payload: dict = {"meta": _config_summary(), "systems": {}}
    payload["meta"]["n_cases"] = len(cases)
    payload["meta"]["judge_enabled"] = not args.no_judge

    for system in systems:
        partial_path = args.out.with_name(f".partial-{system}.jsonl")
        if partial_path.exists():
            partial_path.unlink()
        results = run_system(
            system,
            cases,
            judge_model=judge_model,
            do_judge=not args.no_judge,
            trace_ids=trace_ids,
            sleep_s=args.sleep,
            partial_path=partial_path,
        )
        payload["systems"][system] = {
            "aggregates": aggregate(results, cases),
            "cases": results,
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n== summary ==")
    for system in systems:
        agg = payload["systems"][system]["aggregates"]
        print(
            f"{system}: answer {agg['answer_pass_count']}/{agg['n_cases']} | "
            f"protocol {agg['protocol_pass_count']}/{agg['n_cases']} | "
            f"judge {agg['judge_pass_count']}/{agg['n_cases']} | "
            f"e2e {agg['e2e_pass_count']}/{agg['n_cases']}"
        )
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
