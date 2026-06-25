"""
tools/structured_output.py
Pydantic output schemas for the Writer agent.
Used to validate and serialise final report artifacts.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field, computed_field


class ReportSection(BaseModel):
    """One section of a business report."""
    section_type: str                          # executive_summary | findings | analysis | recommendations
    title:        str
    content:      str                          # Markdown-formatted body
    citations:    list[str] = Field(default_factory=list)
    word_count:   int = 0

    def model_post_init(self, __context: Any) -> None:
        if self.word_count == 0:
            self.word_count = len(self.content.split())


class CritiqueResult(BaseModel):
    """Output of the Writer self-critique step."""
    scores:        dict[str, float]            # criterion → 1–5
    overall_score: float
    passes:        bool                        # True if overall_score >= 3.5
    improvements:  list[str]
    revised_draft: str = ""                    # populated if passes=False


class FullReport(BaseModel):
    """Final assembled report returned to the Orchestrator."""
    title:         str
    query:         str = ""
    session_id:    str = ""
    sections:      list[ReportSection]
    all_citations: list[str] = Field(default_factory=list)
    metadata:      dict[str, Any] = Field(default_factory=dict)
    created_at:    datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @computed_field
    @property
    def total_words(self) -> int:
        return sum(s.word_count for s in self.sections)

    @computed_field
    @property
    def section_count(self) -> int:
        return len(self.sections)

    def to_markdown(self) -> str:
        """Render the report as a Markdown document."""
        lines = [f"# {self.title}", ""]
        if self.query:
            lines += [f"*Research query: {self.query}*", ""]
        lines += [f"*Generated: {self.created_at.strftime('%Y-%m-%d %H:%M UTC')}*", "", "---", ""]

        for section in self.sections:
            # Strip leading heading line if LLM repeated the section title in content
            content = section.content.strip()
            first_line = content.split("\n", 1)[0].lstrip("#").strip()
            if first_line.lower() == section.title.lower():
                content = content.split("\n", 1)[1].lstrip("\n") if "\n" in content else ""
            lines += [f"## {section.title}", "", content, ""]

        if self.all_citations:
            lines += ["---", "## Sources", ""]
            for i, cite in enumerate(self.all_citations, 1):
                lines.append(f"{i}. {cite}")

        return "\n".join(lines)

    def to_json_report(self) -> dict[str, Any]:
        return {
            "title":         self.title,
            "query":         self.query,
            "session_id":    self.session_id,
            "created_at":    self.created_at.isoformat(),
            "section_count": self.section_count,
            "total_words":   self.total_words,
            "sections": [
                {
                    "type":       s.section_type,
                    "title":      s.title,
                    "content":    s.content,
                    "citations":  s.citations,
                    "word_count": s.word_count,
                }
                for s in self.sections
            ],
            "all_citations": self.all_citations,
            "metadata":      self.metadata,
        }
