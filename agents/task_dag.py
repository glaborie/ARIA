"""
agents/task_dag.py
TaskDAG — the Orchestrator's execution plan.

The Orchestrator asks the LLM to decompose a user query into a DAG of tasks.
Each task maps to one skill on one agent. Dependencies are expressed as
task_id references so the Orchestrator can schedule in topological order,
running independent tasks concurrently with asyncio.gather().

Design:
  - DAGTask is an immutable Pydantic model (frozen).
  - TaskDAG validates: no unknown depends_on refs, no cycles.
  - TaskDAGResult accumulates outputs as tasks complete.
  - The LLM produces JSON; TaskDAG.from_llm_json() parses + validates it.
"""
from __future__ import annotations

import json
import uuid
from collections import deque
from typing import Any

from pydantic import BaseModel, Field, model_validator


# ── Individual task node ──────────────────────────────────────────────────────

class DAGTask(BaseModel, frozen=True):
    """One node in the execution DAG."""
    task_id:      str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    skill_name:   str                        # must match a registered SkillSpec
    target_agent: str                        # agent_id to route to
    payload:      dict[str, Any]             # passed as TaskRequest.payload
    depends_on:   tuple[str, ...] = ()       # task_ids that must complete first
    description:  str = ""                  # human-readable intent (for logging)
    parallel_ok:  bool = True               # hint: can run alongside siblings


# ── DAG container ─────────────────────────────────────────────────────────────

class TaskDAG(BaseModel):
    """
    Ordered, validated execution plan for one user query.

    Guarantees:
      - All depends_on references point to real task_ids in this DAG.
      - No cycles (validated via Kahn's topological sort).
      - tasks is stored in topological order (roots first).
    """
    query:      str
    session_id: str
    tasks:      list[DAGTask]

    @model_validator(mode="after")
    def validate_dag(self) -> "TaskDAG":
        ids = {t.task_id for t in self.tasks}

        # 1. All depends_on references must exist
        for task in self.tasks:
            unknown = set(task.depends_on) - ids
            if unknown:
                raise ValueError(
                    f"Task '{task.task_id}' depends on unknown task_ids: {unknown}"
                )

        # 2. No cycles — Kahn's algorithm
        in_degree: dict[str, int] = {t.task_id: 0 for t in self.tasks}
        adjacency: dict[str, list[str]] = {t.task_id: [] for t in self.tasks}
        for task in self.tasks:
            for dep in task.depends_on:
                adjacency[dep].append(task.task_id)
                in_degree[task.task_id] += 1

        queue = deque(tid for tid, deg in in_degree.items() if deg == 0)
        visited = 0
        while queue:
            node = queue.popleft()
            visited += 1
            for neighbour in adjacency[node]:
                in_degree[neighbour] -= 1
                if in_degree[neighbour] == 0:
                    queue.append(neighbour)

        if visited != len(self.tasks):
            raise ValueError("TaskDAG contains a cycle — invalid plan")

        return self

    # ── Scheduling helpers ────────────────────────────────────────────────────

    def ready_tasks(self, completed: set[str]) -> list[DAGTask]:
        """Return tasks whose dependencies are all satisfied."""
        return [
            t for t in self.tasks
            if t.task_id not in completed
            and all(dep in completed for dep in t.depends_on)
        ]

    def roots(self) -> list[DAGTask]:
        """Tasks with no dependencies — can run immediately."""
        return [t for t in self.tasks if not t.depends_on]

    def is_complete(self, completed: set[str]) -> bool:
        return completed >= {t.task_id for t in self.tasks}

    # ── LLM response parser ───────────────────────────────────────────────────

    @classmethod
    def from_llm_json(cls, raw: str, query: str, session_id: str) -> "TaskDAG":
        """
        Parse and validate the JSON the Orchestrator LLM returns.
        Expected shape:
          {
            "tasks": [
              {
                "task_id": "t1",
                "skill_name": "web_search",
                "target_agent": "researcher",
                "payload": {"query": "..."},
                "depends_on": [],
                "description": "Search for recent AI trends",
                "parallel_ok": true
              },
              ...
            ]
          }
        """
        # Strip markdown fences if the LLM wrapped in ```json
        text = raw.strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(
                lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
            )

        data = json.loads(text)
        tasks_raw = data.get("tasks", data) if isinstance(data, dict) else data
        tasks = [DAGTask(**t) for t in tasks_raw]
        return cls(query=query, session_id=session_id, tasks=tasks)


# ── Accumulated results ───────────────────────────────────────────────────────

class TaskDAGResult(BaseModel):
    """
    Mutable accumulator — updated as tasks complete during execution.
    The Orchestrator assembles the final report from this.
    """
    session_id:  str
    query:       str
    outputs:     dict[str, Any] = Field(default_factory=dict)   # task_id → output dict
    errors:      dict[str, str] = Field(default_factory=dict)   # task_id → error msg
    sources:     list[str]      = Field(default_factory=list)
    completed:   set[str]       = Field(default_factory=set)
    failed:      set[str]       = Field(default_factory=set)
    tokens_used: int            = 0   # running total, approximated when agents don't report exact counts

    model_config = {"arbitrary_types_allowed": True}

    def record_success(self, task_id: str, output: dict[str, Any], sources: list[str] = [], tokens_used: int = 0) -> None:
        self.outputs[task_id] = output
        self.completed.add(task_id)
        self.sources.extend(s for s in sources if s not in self.sources)
        self.tokens_used += tokens_used

    def record_failure(self, task_id: str, error: str) -> None:
        self.errors[task_id] = error
        self.failed.add(task_id)
        self.completed.add(task_id)   # mark done so dependents can be skipped

    def get_context_for_writer(self) -> dict[str, Any]:
        """Flatten all successful outputs into a context dict for the Writer."""
        ctx: dict[str, Any] = {"query": self.query, "sources": self.sources}
        for task_id, output in self.outputs.items():
            # Merge summary fields from Researcher + Analyst into context
            for key in ("summary", "key_findings", "stdout", "passages"):
                if key in output:
                    existing = ctx.get(key, "")
                    if isinstance(existing, str):
                        ctx[key] = (existing + "\n\n" + str(output[key])).strip()
                    elif isinstance(existing, list):
                        ctx[key] = existing + (output[key] if isinstance(output[key], list) else [output[key]])
                    else:
                        ctx[key] = output[key]
        return ctx
