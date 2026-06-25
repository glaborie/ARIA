"""
tests/test_orchestrator.py
Phase 3 tests — TaskDAG, OrchestratorAgent, session store, and API routes.

Fast tests (no LLM/Redis): TestTaskDAG, TestSessionStore, TestAPIRoutes
Integration (needs LiteLLM): marked @pytest.mark.integration
"""
from __future__ import annotations

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agents.task_dag import DAGTask, TaskDAG, TaskDAGResult


# ── TaskDAG ───────────────────────────────────────────────────────────────────

class TestTaskDAG:

    def _make_dag(self) -> TaskDAG:
        return TaskDAG(
            query="AI trends 2026",
            session_id="s1",
            tasks=[
                DAGTask(task_id="t1", skill_name="web_search",   target_agent="researcher",
                        payload={"query": "AI trends"}, parallel_ok=True),
                DAGTask(task_id="t2", skill_name="rag_retrieve",  target_agent="researcher",
                        payload={"query": "AI trends"}, parallel_ok=True),
                DAGTask(task_id="t3", skill_name="draft_section", target_agent="writer",
                        payload={"section_type": "findings", "context": {}},
                        depends_on=("t1", "t2")),
                DAGTask(task_id="t4", skill_name="format_report", target_agent="writer",
                        payload={"sections": [], "title": "AI trends"},
                        depends_on=("t3",)),
            ],
        )

    def test_roots(self):
        dag = self._make_dag()
        roots = dag.roots()
        assert {t.task_id for t in roots} == {"t1", "t2"}

    def test_ready_tasks_initial(self):
        dag   = self._make_dag()
        ready = dag.ready_tasks(completed=set())
        assert {t.task_id for t in ready} == {"t1", "t2"}

    def test_ready_tasks_after_t1_t2(self):
        dag   = self._make_dag()
        ready = dag.ready_tasks(completed={"t1", "t2"})
        assert {t.task_id for t in ready} == {"t3"}

    def test_ready_tasks_after_t3(self):
        dag   = self._make_dag()
        ready = dag.ready_tasks(completed={"t1", "t2", "t3"})
        assert {t.task_id for t in ready} == {"t4"}

    def test_is_complete(self):
        dag = self._make_dag()
        assert not dag.is_complete({"t1", "t2", "t3"})
        assert dag.is_complete({"t1", "t2", "t3", "t4"})

    def test_cycle_detection(self):
        with pytest.raises(ValueError, match="cycle"):
            TaskDAG(
                query="q", session_id="s",
                tasks=[
                    DAGTask(task_id="a", skill_name="web_search", target_agent="researcher",
                            payload={}, depends_on=("b",)),
                    DAGTask(task_id="b", skill_name="web_search", target_agent="researcher",
                            payload={}, depends_on=("a",)),
                ],
            )

    def test_unknown_dependency_raises(self):
        with pytest.raises(ValueError, match="unknown task_ids"):
            TaskDAG(
                query="q", session_id="s",
                tasks=[
                    DAGTask(task_id="t1", skill_name="web_search", target_agent="researcher",
                            payload={}, depends_on=("nonexistent",)),
                ],
            )

    def test_from_llm_json(self):
        raw = """
        {
          "tasks": [
            {"task_id": "t1", "skill_name": "web_search", "target_agent": "researcher",
             "payload": {"query": "AI"}, "depends_on": [], "description": "search", "parallel_ok": true},
            {"task_id": "t2", "skill_name": "format_report", "target_agent": "writer",
             "payload": {"title": "AI", "sections": []}, "depends_on": ["t1"],
             "description": "format", "parallel_ok": false}
          ]
        }"""
        dag = TaskDAG.from_llm_json(raw, query="AI trends", session_id="s1")
        assert len(dag.tasks) == 2
        assert dag.tasks[0].skill_name == "web_search"

    def test_from_llm_json_strips_markdown_fences(self):
        raw = '```json\n{"tasks": [{"task_id":"t1","skill_name":"web_search","target_agent":"researcher","payload":{"query":"q"},"depends_on":[],"description":"","parallel_ok":true}]}\n```'
        dag = TaskDAG.from_llm_json(raw, query="q", session_id="s")
        assert len(dag.tasks) == 1

    def test_dag_result_accumulates(self):
        result = TaskDAGResult(session_id="s", query="q")
        result.record_success("t1", {"summary": "AI is growing", "sources": []}, sources=["https://a.com"])
        result.record_failure("t2", "timeout")
        assert "t1" in result.completed
        assert "t2" in result.completed
        assert "t2" in result.failed
        assert result.outputs["t1"]["summary"] == "AI is growing"
        assert result.errors["t2"] == "timeout"
        assert "https://a.com" in result.sources

    def test_get_context_for_writer(self):
        result = TaskDAGResult(session_id="s", query="test query")
        result.record_success("t1", {"summary": "AI grew fast.", "key_findings": ["finding1"]})
        result.record_success("t2", {"stdout": "42.0\n"})
        ctx = result.get_context_for_writer()
        assert "AI grew fast." in ctx["summary"]
        assert "42.0" in ctx["stdout"]
        assert ctx["query"] == "test query"


# ── Session Store ─────────────────────────────────────────────────────────────

class TestSessionStore:

    def setup_method(self):
        # Fresh store per test
        import api.session_store as ss
        ss._store = None

    @pytest.mark.asyncio
    async def test_create_and_get(self):
        from api.session_store import get_store
        store = get_store()
        rec = await store.create("What is AI?")
        retrieved = await store.get(rec.run_id)
        assert retrieved is not None
        assert retrieved.query == "What is AI?"
        assert retrieved.status == "queued"

    @pytest.mark.asyncio
    async def test_update_status(self):
        from api.session_store import get_store, RunStatus
        store = get_store()
        rec = await store.create("query")
        await store.update_status(rec.run_id, RunStatus.RUNNING)
        updated = await store.get(rec.run_id)
        assert updated.status == "running"

    @pytest.mark.asyncio
    async def test_set_result(self):
        from api.session_store import get_store
        store = get_store()
        rec = await store.create("query")
        await store.set_result(rec.run_id, {"markdown": "# Report", "json_report": {}})
        updated = await store.get(rec.run_id)
        assert updated.status == "done"
        assert updated.result["markdown"] == "# Report"

    @pytest.mark.asyncio
    async def test_set_error(self):
        from api.session_store import get_store
        store = get_store()
        rec = await store.create("query")
        await store.set_error(rec.run_id, "LLM timeout")
        updated = await store.get(rec.run_id)
        assert updated.status == "failed"
        assert updated.error == "LLM timeout"

    @pytest.mark.asyncio
    async def test_clarification_round_trip(self):
        from api.session_store import get_store, RunStatus
        import asyncio
        store = get_store()
        rec = await store.create("query")

        # Simulate agent setting clarification
        await store.set_clarification(rec.run_id, "Which market?", ["SME", "Enterprise"])
        updated = await store.get(rec.run_id)
        assert updated.status == "waiting"
        assert updated.clarification_question == "Which market?"

        # Simulate human answering
        ok = await store.resolve_clarification(rec.run_id, "SME")
        assert ok is True
        resolved = await store.get(rec.run_id)
        assert resolved.status == "running"
        assert resolved._clarification_answer == "SME"

    @pytest.mark.asyncio
    async def test_resolve_unknown_run_returns_false(self):
        from api.session_store import get_store
        store = get_store()
        ok = await store.resolve_clarification("nonexistent-run-id", "answer")
        assert ok is False

    @pytest.mark.asyncio
    async def test_list_recent(self):
        from api.session_store import get_store
        store = get_store()
        for i in range(3):
            await store.create(f"query {i}")
        records = await store.list_recent(limit=10)
        assert len(records) == 3


# ── Orchestrator unit tests (mocked LLM + workers) ───────────────────────────

class TestOrchestratorUnit:

    def _make_orchestrator(self):
        from agents.orchestrator import OrchestratorAgent
        from bus.broker import RedisBroker
        broker = MagicMock(spec=RedisBroker)
        from skills.registry import reset_registry, get_registry
        reset_registry()
        orch = OrchestratorAgent(broker=broker, registry=get_registry())
        return orch

    @pytest.mark.asyncio
    async def test_fallback_plan_structure(self):
        orch = self._make_orchestrator()
        dag  = orch._fallback_plan("AI trends 2026", "sess-1")
        assert len(dag.tasks) == 4
        skills = [t.skill_name for t in dag.tasks]
        assert "web_search"    in skills
        assert "rag_retrieve"  in skills
        assert "draft_section" in skills
        assert "format_report" in skills

    @pytest.mark.asyncio
    async def test_fallback_plan_is_valid_dag(self):
        orch = self._make_orchestrator()
        dag  = orch._fallback_plan("test query", "sess-1")
        # Should not raise — validates internally
        ready = dag.ready_tasks(set())
        assert len(ready) == 2   # web_search + rag_retrieve run first

    def test_format_skill_summary_empty(self):
        orch = self._make_orchestrator()
        summary = orch._format_skill_summary()
        assert "(no skills registered)" in summary

    def test_format_skill_summary_with_skills(self):
        from agents.orchestrator import OrchestratorAgent
        from bus.broker import RedisBroker
        from skills.registry import reset_registry, get_registry
        from agents.researcher import ResearcherAgent

        reset_registry()
        registry = get_registry()
        broker   = MagicMock(spec=RedisBroker)
        ResearcherAgent(broker=broker).register_skills(registry)

        orch = OrchestratorAgent(broker=broker, registry=registry)
        summary = orch._format_skill_summary()
        assert "web_search" in summary
        assert "researcher" in summary

    @pytest.mark.asyncio
    async def test_enrich_payload_injects_context(self):
        orch   = self._make_orchestrator()
        result = TaskDAGResult(session_id="s", query="AI trends")
        result.record_success("t1", {"summary": "AI grew 280%.", "key_findings": []})
        result.record_success("t2", {"passages": []})

        task = DAGTask(
            task_id="t3", skill_name="draft_section", target_agent="writer",
            payload={"section_type": "findings"},
            depends_on=("t1", "t2"),
        )
        payload = orch._enrich_payload(task, result)
        assert "context" in payload
        assert "AI grew 280%" in str(payload["context"])

    @pytest.mark.asyncio
    async def test_enrich_payload_format_report_injects_sections(self):
        orch   = self._make_orchestrator()
        result = TaskDAGResult(session_id="s", query="q")
        result.record_success("t3", {
            "section_type": "findings", "title": "Key Findings",
            "content": "content", "citations": [], "word_count": 1,
        })

        task = DAGTask(
            task_id="t4", skill_name="format_report", target_agent="writer",
            payload={},
            depends_on=("t3",),
        )
        payload = orch._enrich_payload(task, result)
        assert len(payload["sections"]) == 1
        assert payload["sections"][0]["section_type"] == "findings"
        assert "title" in payload

    @pytest.mark.asyncio
    async def test_execute_dag_runs_all_tasks(self):
        from agents.orchestrator import OrchestratorAgent
        from bus.broker import RedisBroker
        from skills.registry import reset_registry, get_registry

        reset_registry()
        broker = MagicMock(spec=RedisBroker)
        orch   = OrchestratorAgent(broker=broker, registry=get_registry())

        # Mock worker that always succeeds
        mock_worker = MagicMock()
        mock_worker.run_task = AsyncMock(return_value={"summary": "done", "sources": []})
        orch._workers = {"researcher": mock_worker, "writer": mock_worker}

        dag = TaskDAG(
            query="test", session_id="s",
            tasks=[
                DAGTask(task_id="t1", skill_name="web_search",  target_agent="researcher", payload={}),
                DAGTask(task_id="t2", skill_name="draft_section", target_agent="writer",   payload={}, depends_on=("t1",)),
            ],
        )
        result = TaskDAGResult(session_id="s", query="test")
        await orch._execute_dag(dag, result)

        assert dag.is_complete(result.completed)
        assert "t1" in result.outputs
        assert "t2" in result.outputs
        assert not result.failed

    @pytest.mark.asyncio
    async def test_execute_dag_handles_task_failure(self):
        from agents.orchestrator import OrchestratorAgent
        from bus.broker import RedisBroker
        from skills.registry import reset_registry, get_registry

        reset_registry()
        broker = MagicMock(spec=RedisBroker)
        orch   = OrchestratorAgent(broker=broker, registry=get_registry())

        mock_worker = MagicMock()
        mock_worker.run_task = AsyncMock(side_effect=RuntimeError("LLM exploded"))
        orch._workers = {"researcher": mock_worker}

        dag = TaskDAG(
            query="q", session_id="s",
            tasks=[
                DAGTask(task_id="t1", skill_name="web_search", target_agent="researcher", payload={}),
            ],
        )
        result = TaskDAGResult(session_id="s", query="q")
        await orch._execute_dag(dag, result)

        assert "t1" in result.failed
        assert "LLM exploded" in result.errors["t1"]


# ── FastAPI route tests ───────────────────────────────────────────────────────

class TestAPIRoutes:

    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from api.main import app
        import api.session_store as ss
        ss._store = None

        # Mock the orchestrator so tests don't need real LLM
        mock_orch = MagicMock()
        mock_orch._workers = {"researcher": MagicMock(), "writer": MagicMock()}
        mock_orch.run = AsyncMock(return_value={
            "markdown":      "# Test Report\n\nContent here.",
            "json_report":   {"title": "Test Report", "sections": []},
            "section_count": 1,
            "total_words":   3,
            "all_citations": [],
            "session_id":    "test-session",
            "query":         "test query",
        })

        mock_broker = MagicMock()
        mock_broker.ping    = AsyncMock(return_value=True)
        mock_broker.connect = AsyncMock()
        mock_broker.close   = AsyncMock()

        from skills.registry import reset_registry, get_registry
        reset_registry()
        mock_registry = get_registry()

        app.state.orchestrator = mock_orch
        app.state.broker       = mock_broker
        app.state.registry     = mock_registry

        return TestClient(app)

    def test_root(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.json()["name"] == "ARIA"

    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert "status"          in data
        assert "registry_skills" in data
        assert "workers"         in data

    def test_registry_endpoint(self, client):
        resp = client.get("/registry")
        assert resp.status_code == 200
        data = resp.json()
        assert "summary" in data
        assert "skills"  in data

    def test_run_accepts_query(self, client):
        resp = client.post("/run", json={"query": "What are the latest AI trends?"})
        assert resp.status_code == 202
        data = resp.json()
        assert "run_id"     in data
        assert "session_id" in data
        assert data["status"] == "queued"

    def test_run_rejects_short_query(self, client):
        resp = client.post("/run", json={"query": "AI"})
        assert resp.status_code == 422

    def test_status_unknown_run(self, client):
        resp = client.get("/status/nonexistent-id")
        assert resp.status_code == 404

    def test_status_after_run(self, client):
        run_resp = client.post("/run", json={"query": "AI trends in enterprise 2026"})
        run_id   = run_resp.json()["run_id"]
        status   = client.get(f"/status/{run_id}")
        assert status.status_code == 200
        assert status.json()["run_id"] == run_id

    def test_resume_unknown_run(self, client):
        resp = client.post("/resume/bad-id", json={"answer": "SME"})
        assert resp.status_code == 404

    def test_sessions_empty(self, client):
        resp = client.get("/sessions")
        assert resp.status_code == 200
        assert resp.json()["count"] == 0

    def test_sessions_after_run(self, client):
        client.post("/run", json={"query": "What are the latest AI trends?"})
        resp = client.get("/sessions")
        assert resp.status_code == 200
        assert resp.json()["count"] == 1
