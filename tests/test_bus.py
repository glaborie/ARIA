"""
tests/test_bus.py
Phase 1 smoke tests — message serialisation and broker round-trip.

Fast tests (no Redis needed): test_messages_*
Integration tests (requires Redis): test_broker_*
Run fast only:   pytest tests/test_bus.py -k "not broker"
Run all:         pytest tests/test_bus.py  (needs docker compose up -d redis)
"""

from __future__ import annotations

import json
import pytest

from bus.messages import (
    Abort,
    ClarificationReply,
    ClarificationRequest,
    EscalateToHuman,
    Heartbeat,
    MessageType,
    RiskLevel,
    TaskRequest,
    TaskResult,
    TaskStatus,
    deserialise,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def task_request() -> TaskRequest:
    return TaskRequest(
        session_id="sess-001",
        task_id="task-001",
        sender="orchestrator",
        skill_name="web_search",
        target_agent="researcher",
        payload={"query": "agentic AI trends 2026", "max_results": 5},
        risk_level=RiskLevel.LOW,
    )


@pytest.fixture
def task_result() -> TaskResult:
    return TaskResult(
        session_id="sess-001",
        task_id="task-001",
        sender="researcher",
        status=TaskStatus.DONE,
        output={"summary": "Agentic AI is growing fast.", "sources": ["https://example.com"]},
        tokens_used=420,
        latency_ms=1234,
    )


# ── Message serialisation ─────────────────────────────────────────────────────

class TestMessages:

    def test_task_request_roundtrip(self, task_request):
        raw   = task_request.to_json()
        recovered = TaskRequest.from_json(raw)
        assert recovered.skill_name    == task_request.skill_name
        assert recovered.target_agent  == task_request.target_agent
        assert recovered.payload       == task_request.payload

    def test_task_result_roundtrip(self, task_result):
        raw       = task_result.to_json()
        recovered = TaskResult.from_json(raw)
        assert recovered.status      == TaskStatus.DONE
        assert recovered.tokens_used == 420

    def test_clarification_request(self):
        msg = ClarificationRequest(
            session_id="s", task_id="t", sender="researcher",
            question="Which market segment should I focus on?",
            options=["SME", "Enterprise", "Both"],
        )
        raw       = msg.to_json()
        recovered = ClarificationRequest.from_json(raw)
        assert recovered.options == ["SME", "Enterprise", "Both"]

    def test_escalate_to_human(self):
        msg = EscalateToHuman(
            session_id="s", task_id="t", sender="analyst",
            reason="Code execution would delete production data",
            risk_level=RiskLevel.HIGH,
        )
        assert msg.risk_level == RiskLevel.HIGH

    def test_heartbeat(self):
        hb  = Heartbeat(session_id="s", task_id="t", sender="researcher", progress_pct=40)
        raw = hb.to_json()
        assert json.loads(raw)["progress_pct"] == 40

    def test_abort(self):
        ab  = Abort(session_id="s", task_id="t", sender="orchestrator", reason="user cancelled")
        raw = ab.to_json()
        assert json.loads(raw)["reason"] == "user cancelled"

    def test_deserialise_factory_task_request(self, task_request):
        raw = task_request.to_json()
        msg = deserialise(raw)
        assert isinstance(msg, TaskRequest)
        assert msg.message_type == MessageType.TASK_REQUEST

    def test_deserialise_factory_task_result(self, task_result):
        raw = task_result.to_json()
        msg = deserialise(raw)
        assert isinstance(msg, TaskResult)

    def test_task_result_failed(self):
        msg = TaskResult(
            session_id="s", task_id="t", sender="analyst",
            status=TaskStatus.FAILED,
            output={},
            error="Sandbox timeout after 60s",
        )
        assert msg.status == TaskStatus.FAILED
        assert "timeout" in (msg.error or "")

    def test_message_ids_unique(self, task_request, task_result):
        assert task_request.message_id != task_result.message_id

    def test_message_type_enum_values(self):
        assert MessageType.TASK_REQUEST   == "task_request"
        assert MessageType.TASK_RESULT    == "task_result"
        assert MessageType.ABORT          == "abort"


# ── Skill registry ────────────────────────────────────────────────────────────

class TestSkillRegistry:

    def setup_method(self):
        from skills.registry import reset_registry, get_registry
        reset_registry()
        self.registry = get_registry()

    def test_register_and_get(self):
        from skills.registry import SkillSpec
        spec = SkillSpec(
            name="web_search",
            agent_id="researcher",
            description="Search the web.",
            input_schema={"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            output_schema={"type": "object"},
        )
        self.registry.register(spec)
        retrieved = self.registry.get("web_search")
        assert retrieved.agent_id == "researcher"

    def test_agent_for(self):
        from skills.registry import SkillSpec
        self.registry.register(SkillSpec(
            name="run_python", agent_id="analyst", description="Run Python.",
            input_schema={"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
            output_schema={"type": "object"},
        ))
        assert self.registry.agent_for("run_python") == "analyst"

    def test_duplicate_raises(self):
        from skills.registry import SkillSpec
        spec = SkillSpec(
            name="draft_section", agent_id="writer", description="Draft.",
            input_schema={"type": "object"}, output_schema={"type": "object"},
        )
        self.registry.register(spec)
        with pytest.raises(ValueError, match="already registered"):
            self.registry.register(spec)

    def test_unknown_skill_raises(self):
        with pytest.raises(KeyError, match="Unknown skill"):
            self.registry.get("nonexistent")

    def test_validate_payload_missing_required(self):
        from skills.registry import SkillSpec
        self.registry.register(SkillSpec(
            name="summarise", agent_id="researcher", description="Summarise.",
            input_schema={"type": "object", "properties": {"documents": {"type": "array"}}, "required": ["documents"]},
            output_schema={"type": "object"},
        ))
        with pytest.raises(ValueError, match="missing required fields"):
            self.registry.validate_payload("summarise", {})

    def test_search(self):
        from skills.registry import SkillSpec
        self.registry.register(SkillSpec(
            name="rag_retrieve", agent_id="researcher", description="Retrieve from vector store.",
            input_schema={"type": "object"}, output_schema={"type": "object"},
            tags=("rag", "retrieval"),
        ))
        results = self.registry.search("rag")
        assert any(s.name == "rag_retrieve" for s in results)

    def test_summary(self):
        from skills.registry import SkillSpec
        self.registry.register(SkillSpec(
            name="format_report", agent_id="writer", description="Format.",
            input_schema={"type": "object"}, output_schema={"type": "object"},
        ))
        summary = self.registry.summary()
        assert "writer" in summary
        assert "format_report" in summary["writer"]


# ── Broker integration (requires Redis) ───────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.integration
class TestBrokerRoundTrip:
    """
    Requires:  docker compose up -d redis
    Run with:  pytest tests/test_bus.py -m integration
    """

    async def test_publish_and_receive(self, task_request):
        import asyncio
        from bus.broker import RedisBroker

        broker = RedisBroker("redis://localhost:6379/0")
        await broker.connect()

        received: list = []

        async def listen():
            async for msg in broker.listen("researcher"):
                received.append(msg)
                break  # stop after first message

        listener = asyncio.create_task(listen())
        await asyncio.sleep(0.1)  # let subscriber register
        await broker.publish(task_request)
        await asyncio.wait_for(listener, timeout=5.0)

        assert len(received) == 1
        assert isinstance(received[0], TaskRequest)
        assert received[0].skill_name == "web_search"

        await broker.close()

    async def test_kv_store(self):
        from bus.broker import RedisBroker
        broker = RedisBroker("redis://localhost:6379/0")
        await broker.connect()

        await broker.kv_set("test:key", "hello", ttl_s=10)
        value = await broker.kv_get("test:key")
        assert value == "hello"

        await broker.kv_delete("test:key")
        gone = await broker.kv_get("test:key")
        assert gone is None

        await broker.close()

    async def test_broker_ping(self):
        from bus.broker import RedisBroker
        broker = RedisBroker("redis://localhost:6379/0")
        await broker.connect()
        assert await broker.ping() is True
        await broker.close()
