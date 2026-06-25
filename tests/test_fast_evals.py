"""
tests/test_fast_evals.py
Unit tests for fast eval scoring functions.
No live services required.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from evals.run_fast_evals import (
    check_regression,
    load_baseline,
    load_qa_pairs,
    score_exact_match,
    score_rouge_l,
)


@pytest.fixture(autouse=True)
def patch_paths(tmp_path, monkeypatch):
    monkeypatch.setattr("evals.run_fast_evals.QA_PAIRS_PATH", tmp_path / "qa_pairs.json")
    monkeypatch.setattr("evals.run_fast_evals.BASELINE_PATH", tmp_path / "baseline.json")
    return tmp_path


def _write_qa(tmp_path, entries):
    (tmp_path / "qa_pairs.json").write_text(json.dumps(entries))


def _write_baseline(tmp_path, scores):
    baseline = {
        "version": 1,
        "scores": scores,
        "thresholds": {"rouge_l_drop_max": 0.05},
    }
    (tmp_path / "baseline.json").write_text(json.dumps(baseline))


# ── score_rouge_l ─────────────────────────────────────────────────────────────

def test_rouge_l_identical_strings():
    score = score_rouge_l("the cat sat on the mat", "the cat sat on the mat")
    assert score == pytest.approx(1.0, abs=0.01)


def test_rouge_l_empty_hypothesis():
    score = score_rouge_l("", "some reference text")
    assert score == pytest.approx(0.0, abs=0.01)


def test_rouge_l_partial_overlap():
    score = score_rouge_l("cat on mat", "the cat sat on the mat")
    assert 0.3 < score < 0.9


def test_rouge_l_completely_different():
    score = score_rouge_l("apple orange banana", "the cat sat on the mat")
    assert score < 0.1


# ── score_exact_match ─────────────────────────────────────────────────────────

def test_exact_match_passes_with_enough_sections():
    report = {"section_count": 4, "has_citations": True}
    result = score_exact_match(report, min_section_count=3)
    assert result["section_count_ok"] is True
    assert result["citations_ok"] is True
    assert result["passed"] is True


def test_exact_match_fails_too_few_sections():
    report = {"section_count": 2, "has_citations": True}
    result = score_exact_match(report, min_section_count=3)
    assert result["section_count_ok"] is False
    assert result["passed"] is False


def test_exact_match_fails_no_citations():
    report = {"section_count": 4, "has_citations": False}
    result = score_exact_match(report, min_section_count=3)
    assert result["citations_ok"] is False
    assert result["passed"] is False


# ── check_regression ─────────────────────────────────────────────────────────

def test_no_regression_within_threshold():
    baseline = {"q1": {"rouge_l": 0.5}}
    current  = {"q1": {"rouge_l": 0.48}}
    regressions = check_regression(current, baseline, threshold=0.05)
    assert regressions == []


def test_regression_detected_above_threshold():
    baseline = {"q1": {"rouge_l": 0.5}}
    current  = {"q1": {"rouge_l": 0.40}}
    regressions = check_regression(current, baseline, threshold=0.05)
    assert len(regressions) == 1
    assert regressions[0]["query_id"] == "q1"


def test_regression_multiple_queries():
    baseline = {"q1": {"rouge_l": 0.5}, "q2": {"rouge_l": 0.6}}
    current  = {"q1": {"rouge_l": 0.4}, "q2": {"rouge_l": 0.58}}
    regressions = check_regression(current, baseline, threshold=0.05)
    assert len(regressions) == 1
    assert regressions[0]["query_id"] == "q1"


# ── load helpers ──────────────────────────────────────────────────────────────

def test_load_qa_pairs(tmp_path):
    entries = [{"id": "q1", "query": "test", "reference_sections": [], "reference_citations": [], "min_section_count": 1}]
    _write_qa(tmp_path, entries)
    pairs = load_qa_pairs()
    assert len(pairs) == 1
    assert pairs[0]["id"] == "q1"


def test_load_baseline(tmp_path):
    _write_baseline(tmp_path, {"q1": {"rouge_l": 0.5}})
    baseline = load_baseline()
    assert baseline["scores"]["q1"]["rouge_l"] == pytest.approx(0.5)
