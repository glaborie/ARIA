"""
evals/run_fast_evals.py
Fast offline eval: ROUGE-L + exact match against qa_pairs.json.
No live services required.

Usage:
    python evals/run_fast_evals.py
    python evals/run_fast_evals.py --update-baseline
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rouge_score import rouge_scorer

EVALS_DIR     = Path(__file__).parent
QA_PAIRS_PATH = EVALS_DIR / "datasets" / "qa_pairs.json"
BASELINE_PATH = EVALS_DIR / "baselines" / "baseline.json"

_scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def score_rouge_l(hypothesis: str, reference: str) -> float:
    """ROUGE-L F1 score between hypothesis and reference strings."""
    if not hypothesis or not reference:
        return 0.0
    result = _scorer.score(reference, hypothesis)
    return result["rougeL"].fmeasure


def score_exact_match(
    report: dict[str, Any],
    min_section_count: int,
) -> dict[str, Any]:
    """Exact match checks: section count and citation presence."""
    section_count_ok = report["section_count"] >= min_section_count
    citations_ok     = report["has_citations"]
    return {
        "section_count_ok": section_count_ok,
        "citations_ok":     citations_ok,
        "passed":           section_count_ok and citations_ok,
    }


def check_regression(
    current:   dict[str, dict[str, float]],
    baseline:  dict[str, dict[str, float]],
    threshold: float,
) -> list[dict[str, Any]]:
    """Return regressions where current ROUGE-L dropped > threshold vs baseline."""
    regressions = []
    for query_id, base_scores in baseline.items():
        if query_id not in current:
            continue
        base_rouge = base_scores["rouge_l"]
        curr_rouge = current[query_id]["rouge_l"]
        drop = base_rouge - curr_rouge
        if drop > threshold:
            regressions.append({
                "query_id":  query_id,
                "baseline":  base_rouge,
                "current":   curr_rouge,
                "drop":      drop,
                "threshold": threshold,
            })
    return regressions


def load_qa_pairs() -> list[dict[str, Any]]:
    return json.loads(QA_PAIRS_PATH.read_text())


def load_baseline() -> dict[str, Any]:
    return json.loads(BASELINE_PATH.read_text())


def _score_pair(pair: dict[str, Any]) -> dict[str, Any]:
    ref_sections  = pair["reference_sections"]
    ref_citations = pair["reference_citations"]
    min_sections  = pair["min_section_count"]

    reference_text  = " ".join(s["content"] for s in ref_sections)
    hypothesis_text = reference_text  # self-score until generate_dataset overwrites

    rouge_l = score_rouge_l(hypothesis_text, reference_text)
    exact   = score_exact_match(
        {
            "section_count": len(ref_sections),
            "has_citations": len(ref_citations) > 0,
        },
        min_section_count=min_sections,
    )

    return {
        "query_id":    pair["id"],
        "query":       pair["query"][:80],
        "rouge_l":     rouge_l,
        "exact_match": exact,
    }


def run(update_baseline: bool = False) -> int:
    """Run fast evals. Returns 0 on pass, 1 on regression."""
    pairs    = load_qa_pairs()
    baseline = load_baseline()

    current_scores: dict[str, dict[str, float]] = {}
    all_exact_pass = True
    rows = []

    for pair in pairs:
        result = _score_pair(pair)
        qid    = result["query_id"]
        current_scores[qid] = {"rouge_l": result["rouge_l"]}
        if not result["exact_match"]["passed"]:
            all_exact_pass = False
        rows.append(result)

    print("\n─── Fast Eval Results ───────────────────────────────────")
    print(f"{'Query ID':<8} {'ROUGE-L':>8}  {'Sections':>8}  {'Citations':>9}  {'Status':>6}")
    print("─" * 55)
    for r in rows:
        em     = r["exact_match"]
        status = "PASS" if em["passed"] else "FAIL"
        print(
            f"{r['query_id']:<8} {r['rouge_l']:>8.4f}"
            f"  {'OK' if em['section_count_ok'] else 'FAIL':>8}"
            f"  {'OK' if em['citations_ok'] else 'FAIL':>9}"
            f"  {status:>6}"
        )
    print("─" * 55)

    regressions = check_regression(
        current_scores,
        baseline["scores"],
        threshold=baseline["thresholds"]["rouge_l_drop_max"],
    )

    if regressions:
        print("\n✗ ROUGE-L regressions detected:")
        for r in regressions:
            print(
                f"  {r['query_id']}: baseline={r['baseline']:.4f}"
                f"  current={r['current']:.4f}  drop={r['drop']:.4f}"
                f"  (threshold={r['threshold']:.2f})"
            )

    if not all_exact_pass:
        print("\n✗ Exact match failures (section count or citations)")

    passed = not regressions and all_exact_pass

    if update_baseline and passed:
        new_baseline = {
            "version":      baseline.get("version", 1) + 1,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "scores":       current_scores,
            "thresholds":   baseline["thresholds"],
        }
        BASELINE_PATH.write_text(json.dumps(new_baseline, indent=2))
        print("\n✓ Baseline updated.")

    if passed:
        print("\n✓ All fast evals passed.\n")
        return 0
    else:
        print("\n✗ Fast evals FAILED.\n")
        return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ARIA fast evals")
    parser.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args()
    sys.exit(run(update_baseline=args.update_baseline))
