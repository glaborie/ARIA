"""
agents/analyst.py
AnalystAgent — code execution (E2B), eval metrics (DeepEval), chart generation.

The Analyst receives research output from the Orchestrator and either:
  a) Generates and runs Python to compute statistics / produce charts
  b) Evaluates LLM output quality using DeepEval metrics
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from agents.base import BaseAgent
from bus.messages import TaskRequest
from skills.registry import SkillRegistry
from skills.analyst_skills import ANALYST_SKILLS
from tools.sandbox import run_python

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are the Analyst agent in ARIA. Your job is to write clean, \
correct Python code to analyse data, compute statistics, and generate charts.
Rules:
- Use only: pandas, numpy, matplotlib, json, math, statistics, datetime, collections
- Do NOT use: os, sys, subprocess, requests, open(), file I/O, network calls
- Print results to stdout as JSON where possible
- For charts: use matplotlib and call plt.savefig('/tmp/chart.png', bbox_inches='tight')
- Always print a final JSON summary of key numbers
Output ONLY the Python code — no markdown fences, no explanation."""


def _llm() -> ChatOpenAI:
    return ChatOpenAI(
        model="aria/reasoning",
        base_url=os.getenv("OPENAI_API_BASE", "http://litellm:4000/v1"),
        api_key=os.getenv("OPENAI_API_KEY", "sk-aria-master"),
        temperature=0.0,
        max_completion_tokens=3000,
    )


class AnalystAgent(BaseAgent):

    agent_id = "analyst"

    def register_skills(self, registry: SkillRegistry) -> None:
        registry.register_many(ANALYST_SKILLS)

    async def run_task(self, request: TaskRequest) -> dict[str, Any]:
        match request.skill_name:
            case "run_python":
                return await self._run_python(request.payload)
            case "compute_metrics":
                return await self._compute_metrics(request.payload)
            case "chart":
                return await self._chart(request.payload)
            case _:
                raise ValueError(f"Unknown skill: {request.skill_name}")

    # ── run_python ────────────────────────────────────────────────────────────

    async def _run_python(self, payload: dict[str, Any]) -> dict[str, Any]:
        """
        If payload contains raw code → execute directly.
        If payload contains a 'description' but no 'code' → generate code first.
        """
        code     = payload.get("code", "").strip()
        packages = payload.get("packages", [])
        timeout  = payload.get("timeout_seconds", 30)

        if not code:
            description = payload.get("description", "")
            if not description:
                raise ValueError("run_python requires 'code' or 'description'")
            code = await self._generate_code(description, payload.get("data"))

        result = await run_python(code, timeout_seconds=timeout, packages=packages)
        return result

    async def _generate_code(self, description: str, data: Any = None) -> str:
        """Ask the LLM to write Python code for the given analysis description."""
        data_str = f"\n\nData available as a Python variable `data`:\n{json.dumps(data, indent=2)[:2000]}" if data else ""
        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=f"Write Python code to: {description}{data_str}"),
        ]
        response = await _llm().ainvoke(messages)
        code = response.content.strip()
        # Strip any accidental markdown fences
        if code.startswith("```"):
            lines = code.split("\n")
            code = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
        return code

    # ── compute_metrics ───────────────────────────────────────────────────────

    async def _compute_metrics(self, payload: dict[str, Any]) -> dict[str, Any]:
        output   = payload["output"]
        expected = payload.get("expected", "")
        context  = payload.get("context", [])
        metrics  = payload.get("metrics", ["relevancy", "faithfulness"])

        try:
            return await self._deepeval_metrics(output, expected, context, metrics)
        except Exception as exc:
            logger.warning("DeepEval unavailable (%s) — using heuristic metrics", exc)
            return self._heuristic_metrics(output, expected)

    async def _deepeval_metrics(
        self,
        output: str,
        expected: str,
        context: list[str],
        metric_names: list[str],
    ) -> dict[str, Any]:
        from deepeval import evaluate
        from deepeval.metrics import (
            AnswerRelevancyMetric,
            FaithfulnessMetric,
            ContextualRecallMetric,
        )
        from deepeval.test_case import LLMTestCase

        test_case = LLMTestCase(
            input=expected or output[:100],
            actual_output=output,
            expected_output=expected or "",
            retrieval_context=context or [output],
        )

        active_metrics = []
        if "relevancy"   in metric_names: active_metrics.append(AnswerRelevancyMetric(threshold=0.5))
        if "faithfulness" in metric_names: active_metrics.append(FaithfulnessMetric(threshold=0.5))
        if "recall"       in metric_names: active_metrics.append(ContextualRecallMetric(threshold=0.5))

        scores   = {}
        details  = {}
        all_pass = True

        for metric in active_metrics:
            await metric.a_measure(test_case)
            name          = metric.__class__.__name__.replace("Metric", "").lower()
            scores[name]  = round(metric.score, 3)
            details[name] = {"reason": metric.reason, "passed": metric.passed}
            if not metric.passed:
                all_pass = False

        return {"scores": scores, "passed": all_pass, "details": details}

    def _heuristic_metrics(self, output: str, expected: str) -> dict[str, Any]:
        """Simple token-overlap metrics when DeepEval is unavailable."""
        out_tokens = set(output.lower().split())
        exp_tokens = set(expected.lower().split()) if expected else out_tokens

        overlap   = len(out_tokens & exp_tokens)
        precision = overlap / len(out_tokens) if out_tokens else 0.0
        recall    = overlap / len(exp_tokens) if exp_tokens else 0.0
        f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        scores = {"relevancy": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}
        return {"scores": scores, "passed": f1 >= 0.4, "details": {"method": "heuristic_token_overlap"}}

    # ── chart ─────────────────────────────────────────────────────────────────

    async def _chart(self, payload: dict[str, Any]) -> dict[str, Any]:
        data       = payload["data"]
        chart_type = payload.get("chart_type", "bar")
        title      = payload.get("title", "")
        x_label    = payload.get("x_label", "")
        y_label    = payload.get("y_label", "")

        code = self._build_chart_code(data, chart_type, title, x_label, y_label)
        result = await run_python(code, packages=["matplotlib"])

        # Return base64 PNG if available
        files = result.get("files", [])
        b64   = files[0]["base64"] if files else ""
        return {
            "base64_png":  b64,
            "description": f"{chart_type.capitalize()} chart: {title}",
            "stdout":      result.get("stdout", ""),
            "error":       result.get("error"),
        }

    @staticmethod
    def _build_chart_code(
        data: dict, chart_type: str, title: str, x_label: str, y_label: str
    ) -> str:
        import json as _json
        return f"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import json

data = {_json.dumps(data)}
labels = data.get('labels', list(range(len(data.get('values', [])))))
values = data.get('values', [])

fig, ax = plt.subplots(figsize=(8, 5))
if '{chart_type}' == 'bar':
    ax.bar(labels, values)
elif '{chart_type}' == 'line':
    ax.plot(labels, values, marker='o')
elif '{chart_type}' == 'pie':
    ax.pie(values, labels=labels, autopct='%1.1f%%')

ax.set_title('{title}')
if '{x_label}': ax.set_xlabel('{x_label}')
if '{y_label}': ax.set_ylabel('{y_label}')
plt.tight_layout()
plt.savefig('/tmp/chart.png', bbox_inches='tight', dpi=150)
print(json.dumps({{"chart_type": "{chart_type}", "title": "{title}", "saved": "/tmp/chart.png"}}))
"""
