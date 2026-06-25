"""
tests/test_agents.py
Phase 2 agent tests — tools and run_task() implementations.

Fast tests (no external services): test_sandbox_*, test_structured_output_*, test_researcher_*
Integration (needs LiteLLM + Qdrant): marked with @pytest.mark.integration
"""
from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from bus.messages import RiskLevel, TaskRequest, TaskStatus
from tools.structured_output import CritiqueResult, FullReport, ReportSection


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_request(skill: str, payload: dict, agent: str = "researcher") -> TaskRequest:
    return TaskRequest(
        session_id="test-sess",
        task_id="test-task",
        sender="orchestrator",
        skill_name=skill,
        target_agent=agent,
        payload=payload,
    )


# ── Structured output models ──────────────────────────────────────────────────

class TestStructuredOutput:

    def test_report_section_word_count(self):
        s = ReportSection(
            section_type="findings",
            title="Key Findings",
            content="AI adoption is accelerating. Harness engineering is a new discipline.",
        )
        assert s.word_count == 10

    def test_full_report_markdown(self):
        sections = [
            ReportSection(section_type="executive_summary", title="Executive Summary",
                          content="This report covers AI trends.", citations=["https://example.com"]),
            ReportSection(section_type="findings", title="Key Findings",
                          content="Agentic AI grew 280% YoY."),
        ]
        report = FullReport(title="AI Trends 2026", query="AI trends", sections=sections,
                            all_citations=["https://example.com"])
        md = report.to_markdown()
        assert "# AI Trends 2026" in md
        assert "## Executive Summary" in md
        assert "## Key Findings" in md
        assert "## Sources" in md

    def test_full_report_total_words(self):
        sections = [
            ReportSection(section_type="findings", title="F", content="one two three"),
            ReportSection(section_type="analysis", title="A", content="four five"),
        ]
        report = FullReport(title="T", sections=sections)
        assert report.total_words == 5
        assert report.section_count == 2

    def test_critique_result_passes(self):
        c = CritiqueResult(
            scores={"accuracy": 4, "clarity": 4, "citation": 3, "conciseness": 4},
            overall_score=3.75,
            passes=True,
            improvements=[],
        )
        assert c.passes is True

    def test_critique_result_fails(self):
        c = CritiqueResult(
            scores={"accuracy": 2, "clarity": 2, "citation": 2, "conciseness": 2},
            overall_score=2.0,
            passes=False,
            improvements=["Add citations", "Simplify sentences"],
            revised_draft="Improved draft here.",
        )
        assert c.passes is False
        assert len(c.improvements) == 2

    def test_full_report_to_json(self):
        report = FullReport(
            title="Test", query="q", session_id="s",
            sections=[ReportSection(section_type="findings", title="F", content="content")],
        )
        j = report.to_json_report()
        assert j["title"] == "Test"
        assert j["section_count"] == 1
        assert "sections" in j


# ── Sandbox tool ──────────────────────────────────────────────────────────────

class TestSandbox:

    @pytest.mark.asyncio
    async def test_local_fallback_basic(self):
        from tools.sandbox import run_python
        with patch.dict("os.environ", {}, clear=False):
            # Ensure no E2B key so fallback is used
            import os
            os.environ.pop("E2B_API_KEY", None)
            result = await run_python("print(2 + 2)")
        assert result["exit_code"] == 0
        assert "4" in result["stdout"]

    @pytest.mark.asyncio
    async def test_local_fallback_blocks_dangerous(self):
        from tools.sandbox import run_python
        import os
        os.environ.pop("E2B_API_KEY", None)
        result = await run_python("import os; os.system('ls')")
        assert result["exit_code"] == 1
        assert result["error"] is not None

    @pytest.mark.asyncio
    async def test_local_fallback_syntax_error(self):
        from tools.sandbox import run_python
        import os
        os.environ.pop("E2B_API_KEY", None)
        result = await run_python("def broken(:\n    pass")
        assert result["exit_code"] == 1

    def test_safety_check_flags_os(self):
        from tools.sandbox import _safety_check
        flags = _safety_check("import os\nos.system('rm -rf /')")
        assert "import os" in flags

    def test_safety_check_clean_code(self):
        from tools.sandbox import _safety_check
        flags = _safety_check("x = [1,2,3]\nprint(sum(x))")
        assert flags == []


# ── Search tool (mocked) ──────────────────────────────────────────────────────

class TestSearchTool:

    @pytest.mark.asyncio
    async def test_mock_fallback_no_key(self):
        import os
        os.environ.pop("TAVILY_API_KEY", None)
        from tools.search import web_search
        result = await web_search("AI trends 2026")
        assert "results" in result
        assert "summary" in result
        assert len(result["results"]) > 0

    @pytest.mark.asyncio
    async def test_returns_sources_list(self):
        import os
        os.environ.pop("TAVILY_API_KEY", None)
        from tools.search import web_search
        result = await web_search("test query", max_results=2)
        assert isinstance(result["sources"], list)


# ── Researcher agent ──────────────────────────────────────────────────────────

class TestResearcherAgent:

    @pytest.mark.asyncio
    async def test_web_search_task_mock(self):
        """ResearcherAgent._web_search calls web_search tool and returns expected shape."""
        from agents.researcher import ResearcherAgent
        from bus.broker import RedisBroker

        broker = MagicMock(spec=RedisBroker)
        agent  = ResearcherAgent(broker=broker)
        agent._memory_connected = False   # skip memory

        mock_result = {
            "results": [{"title": "t", "url": "https://example.com", "snippet": "s", "score": 0.9}],
            "summary": "AI is growing.",
            "sources": ["https://example.com"],
            "query_used": "AI trends",
        }

        with patch("agents.researcher.web_search", AsyncMock(return_value=mock_result)):
            result = await agent._web_search({"query": "AI trends", "max_results": 3})

        assert result["summary"] == "AI is growing."
        assert len(result["sources"]) == 1

    @pytest.mark.asyncio
    async def test_rag_retrieve_task_mock(self):
        from agents.researcher import ResearcherAgent
        from bus.broker import RedisBroker

        broker = MagicMock(spec=RedisBroker)
        agent  = ResearcherAgent(broker=broker)

        mock_result = {"passages": [{"text": "Relevant doc", "source": "s", "score": 0.8, "metadata": {}}], "collection": "aria_memory"}

        with patch("agents.researcher.retrieve", AsyncMock(return_value=mock_result)):
            result = await agent._rag_retrieve({"query": "AI trends"})

        assert len(result["passages"]) == 1

    @pytest.mark.asyncio
    async def test_summarise_task_mock(self):
        from agents.researcher import ResearcherAgent
        from bus.broker import RedisBroker
        from langchain_core.messages import AIMessage

        broker = MagicMock(spec=RedisBroker)
        agent  = ResearcherAgent(broker=broker)

        mock_response = AIMessage(content="Summary.\n- Key finding 1\n- Key finding 2\nSources: https://a.com")

        with patch("agents.researcher.ChatOpenAI") as MockLLM:
            MockLLM.return_value.ainvoke = AsyncMock(return_value=mock_response)
            result = await agent._summarise({
                "documents": [{"text": "doc content", "url": "https://a.com"}],
                "focus": "AI trends",
            })

        assert "summary" in result
        assert isinstance(result["key_findings"], list)


# ── Analyst agent ─────────────────────────────────────────────────────────────

class TestAnalystAgent:

    @pytest.mark.asyncio
    async def test_run_python_direct_code(self):
        from agents.analyst import AnalystAgent
        from bus.broker import RedisBroker
        import os
        os.environ.pop("E2B_API_KEY", None)

        broker = MagicMock(spec=RedisBroker)
        agent  = AnalystAgent(broker=broker)
        result = await agent._run_python({"code": "print(6 * 7)"})
        assert result["exit_code"] == 0
        assert "42" in result["stdout"]

    @pytest.mark.asyncio
    async def test_heuristic_metrics(self):
        from agents.analyst import AnalystAgent
        from bus.broker import RedisBroker

        broker = MagicMock(spec=RedisBroker)
        agent  = AnalystAgent(broker=broker)
        result = agent._heuristic_metrics(
            output="the cat sat on the mat",
            expected="the cat sat on the mat",
        )
        assert result["scores"]["f1"] == 1.0
        assert result["passed"] is True

    @pytest.mark.asyncio
    async def test_compute_metrics_falls_back(self):
        from agents.analyst import AnalystAgent
        from bus.broker import RedisBroker

        broker = MagicMock(spec=RedisBroker)
        agent  = AnalystAgent(broker=broker)
        # DeepEval not installed in test env → heuristic fallback
        result = await agent._compute_metrics({
            "output": "hello world test",
            "expected": "hello world test",
        })
        assert "scores" in result
        assert "passed" in result


# ── Writer agent ──────────────────────────────────────────────────────────────

class TestWriterAgent:

    @pytest.mark.asyncio
    async def test_format_report(self):
        from agents.writer import WriterAgent
        from bus.broker import RedisBroker

        broker = MagicMock(spec=RedisBroker)
        agent  = WriterAgent(broker=broker)

        sections = [
            {"section_type": "executive_summary", "title": "Executive Summary",
             "content": "AI is transforming business.", "citations": ["https://example.com"], "word_count": 5},
            {"section_type": "findings", "title": "Key Findings",
             "content": "Agentic AI grew 280% YoY.", "citations": [], "word_count": 5},
        ]
        result = await agent._format_report({
            "sections": sections,
            "title": "AI Trends Report",
            "metadata": {"query": "AI trends", "session_id": "s1"},
        })
        assert "# AI Trends Report" in result["markdown"]
        assert result["section_count"] == 2
        assert result["total_words"] == 10
        assert "https://example.com" in result["all_citations"]

    @pytest.mark.asyncio
    async def test_critique_parse_failure_defaults_to_pass(self):
        from agents.writer import WriterAgent
        from bus.broker import RedisBroker
        from langchain_core.messages import AIMessage

        broker = MagicMock(spec=RedisBroker)
        agent  = WriterAgent(broker=broker)

        bad_response = AIMessage(content="This is not JSON at all.")
        with patch("agents.writer.ChatOpenAI") as MockLLM:
            MockLLM.return_value.ainvoke = AsyncMock(return_value=bad_response)
            result = await agent._critique_draft("some draft", [], "context")

        assert result.passes is True   # defaults to pass on parse failure

    def test_context_to_str_dict(self):
        from agents.writer import WriterAgent
        from bus.broker import RedisBroker
        broker = MagicMock(spec=RedisBroker)
        agent  = WriterAgent(broker=broker)
        result = WriterAgent._context_to_str({"summary": "AI grew", "sources": "example.com"})
        assert "### summary" in result
        assert "AI grew" in result

    def test_extract_citations(self):
        from agents.writer import WriterAgent
        text = "AI grew fast [Source: https://example.com/1] and costs dropped [Source: https://example.com/2]."
        cites = WriterAgent._extract_citations(text)
        assert len(cites) == 2
        assert "https://example.com/1" in cites

    def test_section_title_mapping(self):
        from agents.writer import WriterAgent
        assert WriterAgent._section_title("executive_summary") == "Executive Summary"
        assert WriterAgent._section_title("findings")          == "Key Findings"
        assert WriterAgent._section_title("recommendations")   == "Recommendations"


# ── Skill registration ────────────────────────────────────────────────────────

class TestSkillRegistration:

    def setup_method(self):
        from skills.registry import reset_registry, get_registry
        reset_registry()
        self.registry = get_registry()

    def test_all_skills_register_cleanly(self):
        from bus.broker import RedisBroker
        from agents.researcher import ResearcherAgent
        from agents.analyst import AnalystAgent
        from agents.writer import WriterAgent

        broker = MagicMock(spec=RedisBroker)
        for AgentClass in (ResearcherAgent, AnalystAgent, WriterAgent):
            AgentClass(broker=broker).register_skills(self.registry)

        summary = self.registry.summary()
        assert "researcher" in summary
        assert "analyst"    in summary
        assert "writer"     in summary
        assert "web_search"    in summary["researcher"]
        assert "run_python"    in summary["analyst"]
        assert "format_report" in summary["writer"]

    def test_total_skill_count(self):
        from bus.broker import RedisBroker
        from agents.researcher import ResearcherAgent
        from agents.analyst import AnalystAgent
        from agents.writer import WriterAgent

        broker = MagicMock(spec=RedisBroker)
        for AgentClass in (ResearcherAgent, AnalystAgent, WriterAgent):
            AgentClass(broker=broker).register_skills(self.registry)

        assert len(self.registry) == 9   # 3 + 3 + 3
