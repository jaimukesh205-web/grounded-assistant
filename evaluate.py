"""Runs the evaluation set, scores accuracy, and reports token/cost usage."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from assistant import GroundedAssistant


def run_evaluation(
    kb_path: Path,
    eval_path: Path,
    out_path: Path,
    use_live_gemini: bool = False,
) -> Dict[str, Any]:
    """Run every case in eval_set.json and write scored results to eval_results.json."""
    cases = json.loads(eval_path.read_text(encoding="utf-8"))
    assistant = GroundedAssistant(kb_path=kb_path, use_live_gemini=use_live_gemini)

    results: List[Dict[str, Any]] = []
    by_category: Dict[str, List[bool]] = defaultdict(list)

    for case in cases:
        resp = assistant.ask(case["query"])
        status_match = resp.status == case["expected_status"]
        expected_sub = case.get("expected_substring", "")
        content_match = (
            expected_sub.lower() in resp.answer.lower() if expected_sub else True
        )
        citation_ok = len(resp.citations) > 0 if case["expected_status"] == "answered" else True
        passed = status_match and content_match and citation_ok

        by_category[case["category"]].append(passed)
        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "query": case["query"],
                "expected_status": case["expected_status"],
                "actual_status": resp.status,
                "passed": passed,
                "citations": resp.citations,
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
                "cost_usd": round(resp.usage.cost_usd, 8),
                "answer": resp.answer,
            }
        )

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    summary = {
        "total_cases": total,
        "passed_cases": passed_count,
        "overall_accuracy": round(passed_count / total, 4) if total else 0.0,
        "category_accuracy": {
            cat: round(sum(flags) / len(flags), 4)
            for cat, flags in by_category.items()
        },
        "total_input_tokens": assistant.tracker.total_input_tokens,
        "total_output_tokens": assistant.tracker.total_output_tokens,
        "total_tokens": assistant.tracker.total_tokens,
        "total_cost_usd": round(assistant.tracker.total_cost_usd, 8),
        "results": results,
    }
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the grounded assistant.")
    parser.add_argument("--live", action="store_true", help="Use live Gemini API.")
    args = parser.parse_args()

    base = Path(__file__).parent
    summary = run_evaluation(
        kb_path=base / "knowledge_base.md",
        eval_path=base / "eval_set.json",
        out_path=base / "eval_results.json",
        use_live_gemini=args.live,
    )

    print(
        f"Evaluation complete: {summary['passed_cases']}/{summary['total_cases']} passed "
        f"({summary['overall_accuracy'] * 100:.1f}%)"
    )
    print("Category accuracy:")
    for cat, acc in summary["category_accuracy"].items():
        print(f"  - {cat}: {acc * 100:.1f}%")
    print(
        f"Usage: {summary['total_tokens']} tokens "
        f"(in={summary['total_input_tokens']}, out={summary['total_output_tokens']}), "
        f"estimated cost=${summary['total_cost_usd']:.6f}"
    )


if __name__ == "__main__":
    main()
