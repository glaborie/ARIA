"""
skills/researcher_skills.py — SkillSpec declarations for ResearcherAgent.
These are imported by agents/researcher.py in _skill_specs().
"""
from bus.messages import RiskLevel
from skills.registry import SkillSpec

RESEARCHER_SKILLS: list[SkillSpec] = [
    SkillSpec(
        name="web_search",
        agent_id="researcher",
        description="Search the web for recent information and return ranked results with a summary.",
        input_schema={
            "type": "object",
            "properties": {
                "query":        {"type": "string"},
                "max_results":  {"type": "integer", "default": 5},
                "recency_days": {"type": "integer", "default": 90},
            },
            "required": ["query"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "results":    {"type": "array"},
                "summary":    {"type": "string"},
                "sources":    {"type": "array"},
            },
        },
        risk_level=RiskLevel.LOW,
        max_tokens=4000, timeout_s=30,
        tags=("research", "web", "retrieval"),
    ),
    SkillSpec(
        name="rag_retrieve",
        agent_id="researcher",
        description="Retrieve semantically relevant passages from the Qdrant vector store.",
        input_schema={
            "type": "object",
            "properties": {
                "query":           {"type": "string"},
                "collection":      {"type": "string", "default": "aria_memory"},
                "top_k":           {"type": "integer", "default": 5},
                "score_threshold": {"type": "number",  "default": 0.6},
            },
            "required": ["query"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "passages":   {"type": "array"},
                "collection": {"type": "string"},
            },
        },
        risk_level=RiskLevel.LOW,
        max_tokens=4000, timeout_s=15,
        tags=("rag", "retrieval", "memory"),
    ),
    SkillSpec(
        name="summarise",
        agent_id="researcher",
        description="Synthesise documents or search results into a concise brief with key findings.",
        input_schema={
            "type": "object",
            "properties": {
                "documents": {"type": "array"},
                "focus":     {"type": "string", "default": ""},
                "max_words": {"type": "integer", "default": 300},
            },
            "required": ["documents"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "summary":      {"type": "string"},
                "key_findings": {"type": "array"},
                "sources_used": {"type": "array"},
            },
        },
        risk_level=RiskLevel.LOW,
        max_tokens=2000, timeout_s=20,
        tags=("summarise", "distil"),
    ),
]
