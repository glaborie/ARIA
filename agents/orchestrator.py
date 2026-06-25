"""
agents/orchestrator.py
OrchestratorAgent — the brain of ARIA.

Responsibilities:
  1. Decompose user query into a TaskDAG via LLM
  2. Schedule tasks in topological order, running independent tasks concurrently
  3. Route each task to the correct worker agent via the message bus
  4. Collect TaskResult messages and accumulate into TaskDAGResult
  5. Forward ClarificationRequests / EscalateToHuman to the API layer
  6. Instruct the Writer to assemble the final report
  7. Store the completed report in long-term memory

The Orchestrator does NOT inherit BaseAgent's listen loop — it runs as
the top-level controller initiated directly by the FastAPI /run endpoint.
It communicates with worker agents synchronously via request/reply over Redis.
"""
from __future__ import annotations

import asyncio
import logging
import os
import uuid
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from agents.analyst import AnalystAgent
from agents.base import BaseAgent
from agents.researcher import ResearcherAgent
from agents.task_dag import DAGTask, TaskDAG, TaskDAGResult
from agents.writer import WriterAgent
from bus.broker import RedisBroker
from bus.messages import (
    ClarificationRequest,
    EscalateToHuman,
    MessageType,
    TaskRequest,
    TaskResult,
    TaskStatus,
)
from guardrails.injection import PromptInjectionError, check_injection
from guardrails.pii import mask_pii, unmask_pii
from observability.tracing import log_cost, trace_span
from skills.registry import SkillRegistry, get_registry

logger = logging.getLogger(__name__)

# Hard limits
MAX_CONCURRENT_TASKS  = 3
TASK_TIMEOUT_S        = 120   # per task
PLANNING_TIMEOUT_S    = 30
SESSION_TOKEN_BUDGET  = int(os.getenv("ARIA_SESSION_TOKEN_BUDGET", "60000"))

_PLAN_SYSTEM = """You are the Orchestrator of ARIA, a multi-agent research assistant.
Given a user query, decompose it into a minimal set of tasks that collectively answer it.

Available agents and skills:
{skill_summary}

Rules:
- Use web_search FIRST for any topic needing current information
- Use rag_retrieve if prior research on this topic may already be stored
- Use run_python ONLY when numerical analysis or a chart is genuinely needed
- ALWAYS end with draft_section tasks (one per section type) then format_report
- draft_section payload MUST include "section_type": one of findings, executive_summary, analysis, recommendations
- NEVER put task IDs or dependency references in payload values — context is injected automatically
- Keep the plan to ≤8 tasks — prefer fewer, broader tasks
- Set parallel_ok=true for tasks with no shared dependencies

Return ONLY valid JSON, no explanation, no markdown fences:
{{
  "tasks": [
    {{
      "task_id": "t1",
      "skill_name": "web_search",
      "target_agent": "researcher",
      "payload": {{"query": "..."}},
      "depends_on": [],
      "description": "Search for recent information",
      "parallel_ok": true
    }},
    {{
      "task_id": "t4",
      "skill_name": "draft_section",
      "target_agent": "writer",
      "payload": {{"section_type": "findings"}},
      "depends_on": ["t3"],
      "description": "Write findings section",
      "parallel_ok": false
    }}
  ]
}}"""


def _llm() -> ChatOpenAI:
    return ChatOpenAI(
        model="aria/primary",
        base_url=os.getenv("OPENAI_API_BASE", "http://litellm:4000/v1"),
        api_key=os.getenv("OPENAI_API_KEY", "sk-aria-master"),  # type: ignore[arg-type]
        temperature=0.0,
        max_completion_tokens=2000,
    )


def _estimate_tokens(output: dict[str, Any]) -> int:
    """Cheap ~4-chars-per-token estimate for agents that don't report tokens_used."""
    return len(str(output)) // 4


class OrchestratorAgent(BaseAgent):

    agent_id = "orchestrator"

    def __init__(
        self,
        broker: RedisBroker,
        registry: SkillRegistry | None = None,
    ) -> None:
        super().__init__(broker, registry)
        # Inline worker agents — called directly (same process, no extra containers)
        self._workers: dict[str, BaseAgent] = {}

    def register_skills(self, registry: SkillRegistry) -> None:
        # Orchestrator exposes no skills itself — it owns the workers that do
        pass

    def init_workers(self) -> None:
        """Instantiate worker agents. Called once at API startup."""
        self._workers = {
            "researcher": ResearcherAgent(broker=self.broker, registry=self.registry),
            "analyst":    AnalystAgent(broker=self.broker,    registry=self.registry),
            "writer":     WriterAgent(broker=self.broker,     registry=self.registry),
        }
        for agent in self._workers.values():
            agent.register_skills(self.registry)
        logger.info(
            "Orchestrator: workers ready. Registry: %s", self.registry.summary()
        )

    # ── Main entry point (called by FastAPI /run) ─────────────────────────────

    async def run(
        self,
        query: str,
        session_id: str | None = None,
        *,
        on_clarification=None,   # async callback(ClarificationRequest) → str answer
    ) -> dict[str, Any]:
        """
        Full pipeline: plan → execute → assemble report.

        Returns the FullReport dict (markdown + json_report + metadata).
        Raises OrchestratorError on unrecoverable failure.
        """
        session_id = session_id or str(uuid.uuid4())
        self.log.info("run() session=%s query=%s", session_id, query[:80])

        with trace_span("orchestrator.run", agent_id=self.agent_id, session_id=session_id, task_id=session_id):

            # 0. Guardrails — block injection attempts, mask PII before any LLM sees it
            injection = await check_injection(query)
            if injection.is_injection:
                raise PromptInjectionError(f"Query rejected by guardrails: {injection.reason}")

            masked_query, pii_vault = mask_pii(query)

            # 1. Plan
            dag = await self._plan(masked_query, session_id)
            self.log.info("Plan: %d tasks — %s", len(dag.tasks), [t.skill_name for t in dag.tasks])

            # 2. Execute
            result = TaskDAGResult(session_id=session_id, query=masked_query)
            await self._execute_dag(dag, result, on_clarification=on_clarification)

            # 3. Check for total failure
            if not result.outputs and result.failed:
                raise OrchestratorError(
                    f"All tasks failed: {result.errors}"
                )

            # 4. Assemble report (if Writer tasks didn't run, do it now)
            report = await self._ensure_report(dag, result, masked_query, session_id)

            # 5. De-mask PII back into the final report for the original requester
            if not pii_vault.is_empty():
                report = self._unmask_report(report, pii_vault)
                report["query"] = query

            log_cost(
                session_id=session_id,
                query=query,
                tokens_used=result.tokens_used,
                budget_tokens=SESSION_TOKEN_BUDGET,
                task_count=len(dag.tasks),
                failed_count=len(result.failed),
            )

        return report

    @staticmethod
    def _unmask_report(report: dict[str, Any], pii_vault) -> dict[str, Any]:
        for key in ("markdown", "json_report"):
            value = report.get(key)
            if isinstance(value, str):
                report[key] = unmask_pii(value, pii_vault)
        return report

    # ── Planning ──────────────────────────────────────────────────────────────

    async def _plan(self, query: str, session_id: str) -> TaskDAG:
        """Ask the LLM to produce a TaskDAG JSON for this query."""
        skill_summary = self._format_skill_summary()
        messages = [
            SystemMessage(content=_PLAN_SYSTEM.format(skill_summary=skill_summary)),
            HumanMessage(content=f"Query: {query}"),
        ]

        try:
            resp = await asyncio.wait_for(
                _llm().ainvoke(messages),
                timeout=PLANNING_TIMEOUT_S,
            )
            raw = resp.content if isinstance(resp.content, str) else str(resp.content)
            dag = TaskDAG.from_llm_json(raw, query=query, session_id=session_id)
            return dag
        except Exception as exc:
            self.log.warning("Planning LLM failed (%s) — using fallback plan", exc)
            return self._fallback_plan(query, session_id)

    def _fallback_plan(self, query: str, session_id: str) -> TaskDAG:
        """Hardcoded 4-task plan used when the LLM planner fails."""
        from agents.task_dag import DAGTask
        return TaskDAG(
            query=query,
            session_id=session_id,
            tasks=[
                DAGTask(task_id="t1", skill_name="web_search",      target_agent="researcher",
                        payload={"query": query}, description="Web research",    parallel_ok=True),
                DAGTask(task_id="t2", skill_name="rag_retrieve",     target_agent="researcher",
                        payload={"query": query}, description="Memory retrieval", parallel_ok=True),
                DAGTask(task_id="t3", skill_name="draft_section",    target_agent="writer",
                        payload={"section_type": "findings", "context": {}},
                        depends_on=("t1", "t2"), description="Draft findings",   parallel_ok=False),
                DAGTask(task_id="t4", skill_name="format_report",    target_agent="writer",
                        payload={"sections": [], "title": query[:60]},
                        depends_on=("t3",),      description="Format report",    parallel_ok=False),
            ],
        )

    # ── Execution ─────────────────────────────────────────────────────────────

    async def _execute_dag(
        self,
        dag: TaskDAG,
        result: TaskDAGResult,
        *,
        on_clarification=None,
    ) -> None:
        """
        Topological execution loop.
        Runs all ready tasks concurrently (up to MAX_CONCURRENT_TASKS).
        Waits for completions before scheduling dependents.
        """
        semaphore = asyncio.Semaphore(MAX_CONCURRENT_TASKS)

        while not dag.is_complete(result.completed):
            if result.tokens_used >= SESSION_TOKEN_BUDGET:
                skipped = {t.task_id for t in dag.tasks} - result.completed
                self.log.error(
                    "Token budget exceeded (%d >= %d) — aborting %d remaining tasks: %s",
                    result.tokens_used, SESSION_TOKEN_BUDGET, len(skipped), skipped,
                )
                for task_id in skipped:
                    result.record_failure(task_id, "Aborted: session token budget exceeded")
                break

            ready = dag.ready_tasks(result.completed)
            if not ready:
                # Remaining tasks have unresolved deps (due to failures) — skip them
                skipped = {t.task_id for t in dag.tasks} - result.completed
                self.log.warning("Skipping %d tasks with unresolved deps: %s", len(skipped), skipped)
                result.completed.update(skipped)
                break

            # Launch ready tasks concurrently
            async def run_one(task: DAGTask) -> None:
                async with semaphore:
                    await self._execute_task(task, dag, result, on_clarification=on_clarification)

            await asyncio.gather(*[run_one(t) for t in ready])

    async def _execute_task(
        self,
        task: DAGTask,
        dag: TaskDAG,
        result: TaskDAGResult,
        *,
        on_clarification=None,
    ) -> None:
        """Execute one task: inject context from prior results, dispatch, collect."""
        self.log.info("Executing task %s (%s → %s)", task.task_id, task.skill_name, task.target_agent)

        # Inject accumulated context into the payload before dispatch
        payload = self._enrich_payload(task, result)

        # Route to the correct worker agent
        worker = self._workers.get(task.target_agent)
        if worker is None:
            result.record_failure(task.task_id, f"Unknown agent: {task.target_agent}")
            return

        request = TaskRequest(
            session_id=result.session_id,
            task_id=task.task_id,
            sender=self.agent_id,
            skill_name=task.skill_name,
            target_agent=task.target_agent,
            payload=payload,
        )

        try:
            with trace_span(
                f"orchestrator.task.{task.skill_name}",
                agent_id=self.agent_id,
                session_id=result.session_id,
                task_id=task.task_id,
            ):
                output = await asyncio.wait_for(
                    worker.run_task(request),
                    timeout=TASK_TIMEOUT_S,
                )
            tokens_used = output.get("tokens_used") or _estimate_tokens(output)
            result.record_success(
                task.task_id, output,
                sources=output.get("sources", []),
                tokens_used=tokens_used,
            )
            self.log.info(
                "Task %s done (%s) — ~%d tokens, session total %d/%d",
                task.task_id, task.skill_name, tokens_used, result.tokens_used, SESSION_TOKEN_BUDGET,
            )

        except asyncio.TimeoutError:
            error = f"Task {task.task_id} timed out after {TASK_TIMEOUT_S}s"
            self.log.error(error)
            result.record_failure(task.task_id, error)

        except Exception as exc:
            self.log.exception("Task %s failed: %s", task.task_id, exc)
            result.record_failure(task.task_id, str(exc))

    # ── Context injection ─────────────────────────────────────────────────────

    def _enrich_payload(self, task: DAGTask, result: TaskDAGResult) -> dict[str, Any]:
        """
        Merge outputs from completed dependency tasks into the payload.
        This is how the Writer receives research context from the Researcher.
        """
        payload = dict(task.payload)

        # If this task depends on prior tasks, collect their outputs as context
        if task.depends_on:
            dep_outputs = {
                dep_id: result.outputs[dep_id]
                for dep_id in task.depends_on
                if dep_id in result.outputs
            }

            # For summarise: inject documents from upstream search/retrieval outputs
            if task.skill_name == "summarise":
                docs: list[dict] = []
                for dep_out in dep_outputs.values():
                    if "results" in dep_out:
                        docs.extend(dep_out["results"])
                    if "passages" in dep_out:
                        docs.extend(dep_out["passages"])
                payload.setdefault("documents", docs)
                payload.setdefault("query", result.query)

            # For writing tasks: always override context with real research data
            if task.skill_name in ("draft_section", "format_report", "self_critique"):
                ctx = result.get_context_for_writer()
                payload["context"] = ctx

            # draft_section: ensure section_type is a valid value, not a description string
            if task.skill_name == "draft_section":
                valid = {"findings", "executive_summary", "analysis", "recommendations", "appendix"}
                if payload.get("section_type") not in valid:
                    payload["section_type"] = "findings"

            # self_critique: inject draft from upstream draft_section output
            if task.skill_name == "self_critique":
                for dep_out in dep_outputs.values():
                    if "content" in dep_out:
                        payload.setdefault("draft", dep_out["content"])
                        break
                payload.setdefault("draft", "")

            # For format_report: collect section outputs from ALL completed tasks
            if task.skill_name == "format_report":
                sections = []
                for out in result.outputs.values():
                    if "section_type" in out:
                        sections.append(out)
                if sections:
                    payload["sections"] = sections
                payload.setdefault("title", result.query[:80])
                payload.setdefault("metadata", {
                    "query":      result.query,
                    "session_id": result.session_id,
                    "sources":    result.sources,
                })

        return payload

    # ── Report assembly ───────────────────────────────────────────────────────

    async def _ensure_report(
        self,
        dag: TaskDAG,
        result: TaskDAGResult,
        query: str,
        session_id: str,
    ) -> dict[str, Any]:
        """
        Check if format_report already ran. If not, assemble the report now
        using whatever outputs are available.
        """
        # Look for a completed format_report output
        for task in dag.tasks:
            if task.skill_name == "format_report" and task.task_id in result.outputs:
                report = result.outputs[task.task_id]
                report["session_id"] = session_id
                report["query"]      = query
                return report

        # Fallback: Writer hasn't run — assemble directly from context
        self.log.warning("format_report task not completed — running emergency assembly")
        ctx = result.get_context_for_writer()
        writer = self._workers["writer"]

        # Draft a single findings section from whatever we have
        draft_req = TaskRequest(
            session_id=session_id, task_id="emergency-draft",
            sender=self.agent_id, skill_name="draft_section",
            target_agent="writer",
            payload={"section_type": "findings", "context": ctx},
        )
        section = await writer.run_task(draft_req)

        format_req = TaskRequest(
            session_id=session_id, task_id="emergency-format",
            sender=self.agent_id, skill_name="format_report",
            target_agent="writer",
            payload={
                "sections":  [section],
                "title":     query[:80],
                "metadata":  {"query": query, "session_id": session_id, "sources": result.sources},
            },
        )
        report = await writer.run_task(format_req)
        report["session_id"] = session_id
        report["query"]      = query
        return report

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _format_skill_summary(self) -> str:
        lines = []
        for agent_id, skill_names in self.registry.summary().items():
            for name in skill_names:
                spec = self.registry.get(name)
                lines.append(f"  - {name} (agent: {agent_id}): {spec.description}")
        return "\n".join(lines) if lines else "  (no skills registered)"

    # ── BaseAgent run_task stub (not used — Orchestrator runs top-level) ──────

    async def run_task(self, request: TaskRequest) -> dict[str, Any]:
        raise NotImplementedError("Use OrchestratorAgent.run() directly")


class OrchestratorError(Exception):
    """Raised when the Orchestrator cannot produce a report."""
