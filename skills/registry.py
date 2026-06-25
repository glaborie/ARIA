"""
skills/registry.py
Skill registry — the contract between Orchestrator and worker agents.

Each agent exposes a list of SkillSpec objects describing what it can do.
The Orchestrator loads all registries at startup and uses them for task routing.

Design decisions:
  - SkillSpec is immutable once registered (frozen Pydantic model).
  - input_schema / output_schema are JSON Schema dicts — validated at call time.
  - risk_level gates human-approval logic in the Orchestrator.
  - requires_human_approval overrides risk_level for explicit hard-stops.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, Field

from bus.messages import RiskLevel

logger = logging.getLogger(__name__)


# ── Skill specification ───────────────────────────────────────────────────────

class SkillSpec(BaseModel, frozen=True):
    """
    Immutable description of one capability an agent exposes.

    Example:
        SkillSpec(
            name="web_search",
            agent_id="researcher",
            description="Search the web for recent information on a topic.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
            output_schema={
                "type": "object",
                "properties": {
                    "results": {"type": "array", "items": {"type": "object"}},
                    "summary": {"type": "string"},
                },
            },
            risk_level=RiskLevel.LOW,
            max_tokens=4000,
            timeout_s=30,
        )
    """
    name:                    str
    agent_id:                str
    description:             str
    input_schema:            dict[str, Any]
    output_schema:           dict[str, Any]
    risk_level:              RiskLevel = RiskLevel.LOW
    requires_human_approval: bool = False
    max_tokens:              int = 4000
    timeout_s:               int = 60
    tags:                    tuple[str, ...] = Field(default_factory=tuple)

    def matches(self, query: str) -> bool:
        """Simple keyword match — used by Orchestrator for fuzzy skill lookup."""
        q = query.lower()
        return (
            q in self.name.lower()
            or q in self.description.lower()
            or any(q in tag.lower() for tag in self.tags)
        )


# ── Registry ──────────────────────────────────────────────────────────────────

class SkillRegistry:
    """
    Central registry of all skills across all agents.
    Populated at startup by calling register() for each SkillSpec.
    Thread-safe for reads (dict is populated once, then read-only).
    """

    def __init__(self) -> None:
        # {skill_name: SkillSpec}
        self._skills: dict[str, SkillSpec] = {}
        # {agent_id: [skill_name, ...]}
        self._agent_index: dict[str, list[str]] = {}

    # ── Registration ──────────────────────────────────────────────────────────

    def register(self, spec: SkillSpec) -> None:
        if spec.name in self._skills:
            raise ValueError(f"Skill '{spec.name}' already registered by agent '{self._skills[spec.name].agent_id}'")
        self._skills[spec.name] = spec
        self._agent_index.setdefault(spec.agent_id, []).append(spec.name)
        logger.debug("Registered skill '%s' → agent '%s'", spec.name, spec.agent_id)

    def register_many(self, specs: list[SkillSpec]) -> None:
        for spec in specs:
            self.register(spec)

    # ── Lookup ────────────────────────────────────────────────────────────────

    def get(self, skill_name: str) -> SkillSpec:
        try:
            return self._skills[skill_name]
        except KeyError:
            raise KeyError(f"Unknown skill: '{skill_name}'. Registered: {list(self._skills)}")

    def agent_for(self, skill_name: str) -> str:
        """Return the agent_id responsible for a skill."""
        return self.get(skill_name).agent_id

    def skills_for_agent(self, agent_id: str) -> list[SkillSpec]:
        names = self._agent_index.get(agent_id, [])
        return [self._skills[n] for n in names]

    def search(self, query: str) -> list[SkillSpec]:
        """Return all skills whose name/description/tags contain query."""
        return [s for s in self._skills.values() if s.matches(query)]

    def all_skills(self) -> list[SkillSpec]:
        return list(self._skills.values())

    def summary(self) -> dict[str, list[str]]:
        """agent_id → list of skill names. Useful for Orchestrator system prompt."""
        return {agent: names for agent, names in self._agent_index.items()}

    # ── Validation ────────────────────────────────────────────────────────────

    def validate_payload(self, skill_name: str, payload: dict[str, Any]) -> None:
        """
        Validate payload against the skill's input_schema.
        Raises jsonschema.ValidationError on mismatch.
        Install jsonschema or use a lighter check — here we do required-fields only
        to avoid adding a heavy dependency at skeleton stage.
        """
        spec = self.get(skill_name)
        required = spec.input_schema.get("required", [])
        missing = [k for k in required if k not in payload]
        if missing:
            raise ValueError(f"Skill '{skill_name}' missing required fields: {missing}")

    def __len__(self) -> int:
        return len(self._skills)

    def __repr__(self) -> str:
        return f"SkillRegistry({len(self)} skills across {len(self._agent_index)} agents)"


# ── Singleton ─────────────────────────────────────────────────────────────────
# Loaded once at app startup; imported by agents and Orchestrator.

_registry: SkillRegistry | None = None


def get_registry() -> SkillRegistry:
    global _registry
    if _registry is None:
        _registry = SkillRegistry()
    return _registry


def reset_registry() -> None:
    """Test helper — clears singleton so tests can register fresh skills."""
    global _registry
    _registry = None
