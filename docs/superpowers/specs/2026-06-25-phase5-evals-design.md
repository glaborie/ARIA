# ARIA Phase 5 — Eval Pipeline Design

**Date:** 2026-06-25  
**Scope:** Fast evals (ROUGE + exact match) + Full evals (DeepEval LLM-as-judge) + GitHub Actions CI

---

## Goals

- Prove ARIA produces quality reports with measurable, reproducible scores
- Block PRs that regress report quality (> 5% ROUGE-L drop)
- Log full eval results to MLflow as versioned baselines
- All fast evals run offline (no live services) in < 2 minutes

---

## File Structure

```
evals/
├── datasets/
│   └── qa_pairs.json          # synthetic seed QA pairs (generated once, committed)
├── baselines/
│   └── baseline.json          # ROUGE scores from last accepted run (committed)
├── generate_dataset.py        # one-shot: calls ARIA /run on seed queries → qa_pairs.json
├── run_fast_evals.py          # ROUGE-L + exact match, mocked ARIA output, <2 min
└── run_full_evals.py          # DeepEval metrics against real LiteLLM

.github/workflows/
├── ci.yml                     # PR gate: lint → unit tests → fast evals → Docker build
└── evals.yml                  # merge-to-main: full evals → MLflow log → PR comment
```

---

## Dataset Generation

`generate_dataset.py` is a one-shot script (run manually, output committed):

1. Calls ARIA `POST /run` on 5 seed business queries
2. Waits for completion, captures `FullReport` JSON
3. Stores as `qa_pairs.json`:

```json
[
  {
    "query": "What are the top AI trends in enterprise software for 2025?",
    "reference_sections": [
      {"section_type": "executive_summary", "content": "..."},
      {"section_type": "findings", "content": "..."}
    ],
    "reference_citations": ["url1", "url2"],
    "min_section_count": 3
  }
]
```

---

## Fast Evals (`run_fast_evals.py`)

**No live services required.** Loads `qa_pairs.json`, replays section content through scoring functions.

**Metrics:**
- `rouge_l` — ROUGE-L F1 score per section (using `rouge-score` library)
- `section_count` — exact match: report has `≥ min_section_count` sections
- `citations_present` — at least one citation in `all_citations`

**Regression gate:**  
Loads `baselines/baseline.json`. Fails with exit code 1 if any section's ROUGE-L drops > 5% from baseline.

**Output:**  
Prints score table to stdout. On pass, optionally overwrites `baseline.json` with `--update-baseline` flag.

---

## Full Evals (`run_full_evals.py`)

**Requires:** running LiteLLM proxy, Redis, Qdrant (via Docker services in CI).

**DeepEval metrics:**
- `AnswerRelevancyMetric` — does the report address the original query?
- `FaithfulnessMetric` — are claims in the report grounded in retrieved context?
- `ContextualRecallMetric` — did retrieval surface the needed information?

**MLflow logging:**  
Each run logged as a new MLflow experiment run under `aria-evals`. Params: model alias, date. Metrics: per-metric scores + aggregate. Tags: `run_type=full_eval`.

---

## GitHub Actions

### `ci.yml` — PR gate

Triggers: `push`, `pull_request` to any branch.

Steps:
1. `ruff check .` — lint (fail fast)
2. `pytest tests/ -m "not integration"` — unit tests, no services
3. `python evals/run_fast_evals.py` — ROUGE regression gate
4. `docker build -t aria-api .` — image builds clean

No secrets required (fast evals are offline).

### `evals.yml` — Full eval on merge to main

Triggers: `push` to `main`.

Services block: `redis:7-alpine`, `qdrant/qdrant:latest`.

Secrets required (configured in GitHub repo settings):
- `OPENROUTER_API_KEY`
- `MLFLOW_TRACKING_URI`
- `LANGFUSE_SECRET_KEY`
- `LANGFUSE_PUBLIC_KEY`

Steps:
1. Start services, wait for health checks
2. `python evals/run_full_evals.py` — DeepEval metrics
3. Log results to MLflow via tracking URI
4. Post score summary as comment on the triggering PR via `gh pr comment`

---

## Approach Rationale

**Offline-first fast evals** — CI can run without Docker services, making it fast and reliable. ROUGE-L on static dataset catches regressions in report content quality without LLM API costs.

**Synthetic dataset** — generated from ARIA's own output on seed queries, committed to repo. Zero manual work; scores are relative (regression detection), not absolute quality claims.

**Separate CI workflows** — fast gate on every PR (cheap, fast), full DeepEval only on merge to main (expensive, thorough). Mirrors industry practice for tiered eval pipelines.
