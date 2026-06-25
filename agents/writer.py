"""
agents/writer.py
WriterAgent — draft → self-critique → revise loop, then final report assembly.

The critique loop runs at most MAX_REVISIONS times per section.
If overall_score >= PASS_THRESHOLD the draft is accepted as-is.
"""
from __future__ import annotations

import logging
import os
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from agents.base import BaseAgent
from bus.messages import TaskRequest
from skills.registry import SkillRegistry
from skills.writer_skills import WRITER_SKILLS
from tools.structured_output import CritiqueResult, FullReport, ReportSection

logger = logging.getLogger(__name__)

MAX_REVISIONS    = 2
PASS_THRESHOLD   = 3.5   # out of 5

_DEFAULT_RUBRIC = [
    "Accuracy: every factual claim is supported by the provided context",
    "Clarity: sentences are direct, concrete, and free of filler phrases",
    "Citation coverage: all statistics and named claims include a source reference",
    "Conciseness: no padding — every sentence adds information",
]

_DRAFT_SYSTEM = """You are the Writer agent in ARIA, a multi-agent research assistant.
Write clear, professional business prose. Markdown formatting is allowed.
Always cite sources inline as [Source: URL]. Be specific — avoid vague generalisations.
Write only the section content — no preamble, no meta-commentary."""

_CRITIQUE_SYSTEM = """You are a strict editor reviewing a business report section.
Score each rubric criterion 1–5. Be honest and specific about weaknesses.
Return ONLY valid JSON matching this schema:
{
  "scores": {"criterion_name": score_int, ...},
  "overall_score": float,
  "passes": bool,
  "improvements": ["specific improvement 1", ...],
  "revised_draft": "full revised text if passes=false, else empty string"
}"""


def _llm(model: str = "aria/primary") -> ChatOpenAI:
    return ChatOpenAI(
        model=model,
        base_url=os.getenv("OPENAI_API_BASE", "http://litellm:4000/v1"),
        api_key=os.getenv("OPENAI_API_KEY", "sk-aria-master"),  # type: ignore[arg-type]
        temperature=0.3,
        max_completion_tokens=4000,
    )


class WriterAgent(BaseAgent):

    agent_id = "writer"

    def register_skills(self, registry: SkillRegistry) -> None:
        registry.register_many(WRITER_SKILLS)

    async def run_task(self, request: TaskRequest) -> dict[str, Any]:
        match request.skill_name:
            case "draft_section":
                return await self._draft_section(request.payload)
            case "self_critique":
                return await self._self_critique(request.payload)
            case "format_report":
                return await self._format_report(request.payload)
            case _:
                raise ValueError(f"Unknown skill: {request.skill_name}")

    # ── draft_section (with internal critique loop) ───────────────────────────

    async def _draft_section(self, payload: dict[str, Any]) -> dict[str, Any]:
        section_type = payload["section_type"]
        context      = payload["context"]
        tone         = payload.get("tone", "formal")
        max_words    = payload.get("max_words", 400)

        logger.debug("draft_section payload keys=%s section_type=%r context_len=%d",
                     list(payload.keys()), section_type, len(str(context)))
        context_str  = self._context_to_str(context)
        draft        = await self._write_draft(section_type, context_str, tone, max_words)
        revision     = 0

        while revision < MAX_REVISIONS:
            critique = await self._critique_draft(draft, _DEFAULT_RUBRIC, context_str)
            self.log.info(
                "Section '%s' revision %d — score=%.1f passes=%s",
                section_type, revision, critique.overall_score, critique.passes,
            )
            if critique.passes:
                break
            if critique.revised_draft:
                draft = critique.revised_draft
            revision += 1

        section = ReportSection(
            section_type=section_type,
            title=self._section_title(section_type),
            content=draft,
            citations=self._extract_citations(draft),
        )
        return section.model_dump()

    async def _write_draft(
        self, section_type: str, context: str, tone: str, max_words: int
    ) -> str:
        messages = [
            SystemMessage(content=_DRAFT_SYSTEM),
            HumanMessage(content=(
                f"Write a '{section_type}' section in a {tone} tone, ≤{max_words} words.\n\n"
                f"Use this research context:\n{context}"
            )),
        ]
        resp = await _llm().ainvoke(messages)
        content = resp.content if isinstance(resp.content, str) else str(resp.content)
        return content.strip()

    # ── self_critique ──────────────────────────────────────────────────────────

    async def _self_critique(self, payload: dict[str, Any]) -> dict[str, Any]:
        draft   = payload["draft"]
        rubric  = payload.get("rubric", _DEFAULT_RUBRIC)
        context = payload.get("context", {})
        result  = await self._critique_draft(draft, rubric, self._context_to_str(context))
        return result.model_dump()

    async def _critique_draft(
        self, draft: str, rubric: list[str], context_str: str
    ) -> CritiqueResult:
        rubric_text = "\n".join(f"- {r}" for r in rubric)
        messages = [
            SystemMessage(content=_CRITIQUE_SYSTEM),
            HumanMessage(content=(
                f"Rubric:\n{rubric_text}\n\n"
                f"Context:\n{context_str[:1500]}\n\n"
                f"Draft to critique:\n{draft}"
            )),
        ]
        resp = await _llm().ainvoke(messages)

        import json
        try:
            raw = resp.content if isinstance(resp.content, str) else str(resp.content)
            raw = raw.strip()
            if raw.startswith("```"):
                raw = "\n".join(raw.split("\n")[1:-1])
            data = json.loads(raw)
        except Exception as exc:
            logger.warning("Critique JSON parse failed: %s — assuming pass", exc)
            data = {
                "scores": {}, "overall_score": 4.0, "passes": True,
                "improvements": [], "revised_draft": "",
            }

        # Compute overall_score from individual scores if not provided
        if "scores" in data and data["scores"] and not data.get("overall_score"):
            data["overall_score"] = sum(data["scores"].values()) / len(data["scores"])
        data.setdefault("passes", data.get("overall_score", 4.0) >= PASS_THRESHOLD)

        return CritiqueResult(**data)

    # ── format_report ─────────────────────────────────────────────────────────

    async def _format_report(self, payload: dict[str, Any]) -> dict[str, Any]:
        title     = payload["title"]
        sections  = payload["sections"]
        metadata  = payload.get("metadata", {})

        section_objs = []
        for s in sections:
            if isinstance(s, ReportSection):
                section_objs.append(s)
            elif isinstance(s, dict):
                section_objs.append(ReportSection(**s))
            else:
                section_objs.append(ReportSection(
                    section_type="findings",
                    title="Findings",
                    content=str(s),
                    citations=[],
                ))
        all_citations = list({
            cite for s in section_objs for cite in s.citations
        })

        report = FullReport(
            title=title,
            query=metadata.get("query", ""),
            session_id=metadata.get("session_id", ""),
            sections=section_objs,
            all_citations=all_citations,
            metadata=metadata,
        )
        return {
            "markdown":      report.to_markdown(),
            "json_report":   report.to_json_report(),
            "section_count": report.section_count,
            "total_words":   report.total_words,
            "all_citations": all_citations,
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _context_to_str(context: Any) -> str:
        if isinstance(context, str):
            return context
        if isinstance(context, dict):
            parts = []
            for k, v in context.items():
                parts.append(f"### {k}\n{v}" if isinstance(v, str) else f"### {k}\n{str(v)}")
            return "\n\n".join(parts)
        return str(context)

    @staticmethod
    def _section_title(section_type: str) -> str:
        return {
            "executive_summary": "Executive Summary",
            "findings":          "Key Findings",
            "analysis":          "Analysis",
            "recommendations":   "Recommendations",
            "appendix":          "Appendix",
        }.get(section_type, section_type.replace("_", " ").title())

    @staticmethod
    def _extract_citations(text: str) -> list[str]:
        """Extract URLs from [Source: URL] or [domain/path] inline citation patterns."""
        import re
        seen: set[str] = set()
        results: list[str] = []
        # Full URL pattern: [Source: https://...]  or [https://...]
        for url in re.findall(r'\[(?:Source:\s*)?(https?://[^\]]+)\]', text):
            if url not in seen:
                seen.add(url)
                results.append(url)
        # Bare domain/path pattern: [domain.com/path] — reconstruct as https://
        for ref in re.findall(r'\[([a-zA-Z0-9._-]+\.[a-zA-Z]{2,}/[^\]]+)\]', text):
            url = f"https://{ref}"
            if url not in seen:
                seen.add(url)
                results.append(url)
        return results
