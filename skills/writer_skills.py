"""
skills/writer_skills.py — SkillSpec declarations for WriterAgent.
"""
from bus.messages import RiskLevel
from skills.registry import SkillSpec

WRITER_SKILLS: list[SkillSpec] = [
    SkillSpec(
        name="draft_section",
        agent_id="writer",
        description="Draft one named section of a business report from research context.",
        input_schema={
            "type": "object",
            "properties": {
                "section_type": {"type": "string"},
                "context":      {"type": "object"},
                "tone":         {"type": "string", "default": "formal"},
                "max_words":    {"type": "integer", "default": 400},
            },
            "required": ["section_type", "context"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "section_type": {"type": "string"},
                "title":        {"type": "string"},
                "content":      {"type": "string"},
                "citations":    {"type": "array"},
                "word_count":   {"type": "integer"},
            },
        },
        risk_level=RiskLevel.LOW,
        max_tokens=4000, timeout_s=45,
        tags=("write", "draft", "report"),
    ),
    SkillSpec(
        name="self_critique",
        agent_id="writer",
        description="Critique a drafted section against a rubric and return a revised draft if it fails.",
        input_schema={
            "type": "object",
            "properties": {
                "draft":   {"type": "string"},
                "rubric":  {"type": "array"},
                "context": {"type": "object"},
            },
            "required": ["draft"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "scores":        {"type": "object"},
                "overall_score": {"type": "number"},
                "passes":        {"type": "boolean"},
                "improvements":  {"type": "array"},
                "revised_draft": {"type": "string"},
            },
        },
        risk_level=RiskLevel.LOW,
        max_tokens=4000, timeout_s=45,
        tags=("write", "critique", "evaluation"),
    ),
    SkillSpec(
        name="format_report",
        agent_id="writer",
        description="Assemble all drafted sections into a final structured report (Markdown + JSON).",
        input_schema={
            "type": "object",
            "properties": {
                "sections":  {"type": "array"},
                "title":     {"type": "string"},
                "metadata":  {"type": "object"},
            },
            "required": ["sections", "title"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "markdown":      {"type": "string"},
                "json_report":   {"type": "object"},
                "section_count": {"type": "integer"},
                "total_words":   {"type": "integer"},
                "all_citations": {"type": "array"},
            },
        },
        risk_level=RiskLevel.LOW,
        max_tokens=8000, timeout_s=60,
        tags=("format", "assemble", "report"),
    ),
]
