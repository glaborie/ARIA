"""
skills/analyst_skills.py — SkillSpec declarations for AnalystAgent.
"""
from bus.messages import RiskLevel
from skills.registry import SkillSpec

ANALYST_SKILLS: list[SkillSpec] = [
    SkillSpec(
        name="run_python",
        agent_id="analyst",
        description="Execute Python in an E2B sandbox. Returns stdout, stderr, exit code, and any generated files.",
        input_schema={
            "type": "object",
            "properties": {
                "code":             {"type": "string"},
                "timeout_seconds":  {"type": "integer", "default": 30},
                "packages":         {"type": "array",   "default": []},
            },
            "required": ["code"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "stdout":    {"type": "string"},
                "stderr":    {"type": "string"},
                "exit_code": {"type": "integer"},
                "files":     {"type": "array"},
                "error":     {"type": "string"},
            },
        },
        risk_level=RiskLevel.MEDIUM,
        max_tokens=6000, timeout_s=60,
        tags=("code", "python", "execute", "sandbox"),
    ),
    SkillSpec(
        name="compute_metrics",
        agent_id="analyst",
        description="Evaluate LLM output quality with DeepEval: answer relevancy, faithfulness, contextual recall.",
        input_schema={
            "type": "object",
            "properties": {
                "output":   {"type": "string"},
                "expected": {"type": "string"},
                "context":  {"type": "array"},
                "metrics":  {"type": "array", "default": ["relevancy", "faithfulness"]},
            },
            "required": ["output"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "scores":  {"type": "object"},
                "passed":  {"type": "boolean"},
                "details": {"type": "object"},
            },
        },
        risk_level=RiskLevel.LOW,
        max_tokens=3000, timeout_s=30,
        tags=("eval", "metrics", "quality"),
    ),
    SkillSpec(
        name="chart",
        agent_id="analyst",
        description="Generate a chart PNG from structured data using matplotlib inside E2B.",
        input_schema={
            "type": "object",
            "properties": {
                "data":       {"type": "object"},
                "chart_type": {"type": "string", "default": "bar"},
                "title":      {"type": "string"},
                "x_label":    {"type": "string"},
                "y_label":    {"type": "string"},
            },
            "required": ["data"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "base64_png":  {"type": "string"},
                "description": {"type": "string"},
            },
        },
        risk_level=RiskLevel.LOW,
        max_tokens=3000, timeout_s=30,
        tags=("chart", "visualisation"),
    ),
]
