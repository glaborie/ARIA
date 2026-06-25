"""
evals/run_full_evals.py
Full LLM-as-judge evals using DeepEval + MLflow logging.
Requires: running ARIA API, LiteLLM proxy, Redis, Qdrant.

Usage:
    ARIA_BASE_URL=http://localhost:8000 \
    LITELLM_BASE_URL=http://localhost:4000 \
    MLFLOW_TRACKING_URI=http://localhost:5000 \
    python evals/run_full_evals.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import mlflow
from deepeval import evaluate
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

from evals.run_fast_evals import load_qa_pairs, score_rouge_l

EVALS_DIR        = Path(__file__).parent
LAST_FULL_PATH   = EVALS_DIR / "baselines" / "last_full_eval.json"
ARIA_BASE_URL    = os.getenv("ARIA_BASE_URL", "http://localhost:8000")
LITELLM_BASE_URL = os.getenv("LITELLM_BASE_URL", "http://localhost:4000")
MLFLOW_URI       = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
POLL_INTERVAL    = 5
MAX_WAIT         = 300


class LiteLLMJudge(DeepEvalBaseLLM):
    """Routes DeepEval judge calls through our LiteLLM proxy."""

    def load_model(self):
        from openai import OpenAI
        return OpenAI(
            base_url=f"{LITELLM_BASE_URL}/v1",
            api_key=os.getenv("LITELLM_MASTER_KEY", "sk-aria"),
        )

    def generate(self, prompt: str) -> str:
        client = self.load_model()
        resp = client.chat.completions.create(
            model="aria/primary",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return resp.choices[0].message.content or ""

    async def a_generate(self, prompt: str) -> str:
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return "aria/primary via LiteLLM"


def _submit_and_wait(client: httpx.Client, query: str) -> dict:
    resp = client.post("/run", json={"query": query})
    resp.raise_for_status()
    run_id   = resp.json()["run_id"]
    deadline = time.time() + MAX_WAIT
    while time.time() < deadline:
        status_resp = client.get(f"/status/{run_id}")
        status_resp.raise_for_status()
        data   = status_resp.json()
        status = data["status"]
        if status == "completed":
            return data["result"]
        if status == "failed":
            raise RuntimeError(f"Run {run_id} failed: {data.get('error')}")
        time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"Run {run_id} timed out after {MAX_WAIT}s")


def run() -> int:
    pairs = load_qa_pairs()
    judge = LiteLLMJudge()
    mlflow.set_tracking_uri(MLFLOW_URI)

    metrics_summary: list[dict] = []

    experiment = mlflow.set_experiment("aria-evals")
    with mlflow.start_run(experiment_id=experiment.experiment_id) as mlflow_run:
        mlflow.set_tags({
            "run_type": "full_eval",
            "date":     datetime.now(timezone.utc).isoformat(),
        })

        with httpx.Client(base_url=ARIA_BASE_URL, timeout=60) as client:
            for pair in pairs:
                qid   = pair["id"]
                query = pair["query"]
                print(f"\nEvaluating [{qid}]: {query[:70]}...")

                result        = _submit_and_wait(client, query)
                sections      = result.get("sections", [])
                all_citations = result.get("all_citations", [])
                actual_output = " ".join(s["content"] for s in sections)
                retrieval_ctx = [s["content"] for s in sections]
                ref_text      = " ".join(s["content"] for s in pair["reference_sections"])

                rouge_l = score_rouge_l(actual_output, ref_text)

                test_case = LLMTestCase(
                    input=query,
                    actual_output=actual_output,
                    retrieval_context=retrieval_ctx,
                    expected_output=ref_text,
                )

                relevancy_m    = AnswerRelevancyMetric(threshold=0.5, model=judge)
                faithfulness_m = FaithfulnessMetric(threshold=0.5, model=judge)
                recall_m       = ContextualRecallMetric(threshold=0.5, model=judge)

                evaluate([test_case], [relevancy_m, faithfulness_m, recall_m])

                relevancy    = relevancy_m.score or 0.0
                faithfulness = faithfulness_m.score or 0.0
                recall       = recall_m.score or 0.0

                mlflow.log_metrics({
                    f"{qid}_rouge_l":      rouge_l,
                    f"{qid}_relevancy":    relevancy,
                    f"{qid}_faithfulness": faithfulness,
                    f"{qid}_recall":       recall,
                })

                metrics_summary.append({
                    "query_id":    qid,
                    "rouge_l":     rouge_l,
                    "relevancy":   relevancy,
                    "faithfulness": faithfulness,
                    "recall":      recall,
                    "citations":   len(all_citations),
                })
                print(
                    f"  ROUGE-L={rouge_l:.3f}  relevancy={relevancy:.3f}"
                    f"  faithfulness={faithfulness:.3f}  recall={recall:.3f}"
                )

        n   = len(metrics_summary)
        agg = {
            "mean_rouge_l":      sum(m["rouge_l"]       for m in metrics_summary) / n,
            "mean_relevancy":    sum(m["relevancy"]     for m in metrics_summary) / n,
            "mean_faithfulness": sum(m["faithfulness"]  for m in metrics_summary) / n,
            "mean_recall":       sum(m["recall"]        for m in metrics_summary) / n,
        }
        mlflow.log_metrics(agg)

        summary = {
            "mlflow_run_id": mlflow_run.info.run_id,
            "generated_at":  datetime.now(timezone.utc).isoformat(),
            "aggregate":     agg,
            "per_query":     metrics_summary,
        }
        LAST_FULL_PATH.write_text(json.dumps(summary, indent=2))

    print("\n─── Full Eval Summary ───────────────────────────────────")
    for k, v in agg.items():
        print(f"  {k:<22}: {v:.4f}")
    print(f"\nMLflow run: {MLFLOW_URI}/#/experiments/aria-evals/runs/{mlflow_run.info.run_id}")
    print(f"Results:    {LAST_FULL_PATH}\n")
    return 0


if __name__ == "__main__":
    sys.exit(run())
