"""
agents/base.py
BaseAgent — shared lifecycle, identity, logging, and bus wiring.
All four agents inherit from this class and implement run_task().
"""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from typing import Any

from bus.broker import RedisBroker
from bus.messages import (
    Abort,
    BaseMessage,
    ClarificationRequest,
    EscalateToHuman,
    Heartbeat,
    MessageType,
    RiskLevel,
    TaskRequest,
    TaskResult,
    TaskStatus,
)
from observability.tracing import trace_span
from skills.registry import SkillRegistry, get_registry

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Shared scaffold for all ARIA agents.

    Subclasses must implement:
        agent_id: str           (class attribute)
        run_task(request) -> dict[str, Any]

    Subclasses should call:
        self.register_skills(registry)   in __init__ to publish their SkillSpecs
    """

    agent_id: str = "base"

    def __init__(self, broker: RedisBroker, registry: SkillRegistry | None = None) -> None:
        self.broker   = broker
        self.registry = registry or get_registry()
        self.log      = logging.getLogger(f"aria.agent.{self.agent_id}")
        self._running = False

    # ── Subclass contract ─────────────────────────────────────────────────────

    @abstractmethod
    async def run_task(self, request: TaskRequest) -> dict[str, Any]:
        """
        Execute the task described by request.payload.
        Return a dict that will become TaskResult.output.
        Raise an exception to signal failure — BaseAgent wraps it into TaskResult(FAILED).
        """

    def register_skills(self, registry: SkillRegistry) -> None:
        """
        Override to register this agent's SkillSpecs into the registry.
        Called by start() before the listen loop begins.
        """

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def start(self) -> None:
        """Connect to the bus, register skills, begin processing messages."""
        self.register_skills(self.registry)
        self._running = True
        self.log.info("Agent '%s' started", self.agent_id)
        await self._listen_loop()

    async def stop(self) -> None:
        self._running = False
        self.log.info("Agent '%s' stopping", self.agent_id)

    # ── Message loop ──────────────────────────────────────────────────────────

    async def _listen_loop(self) -> None:
        async for message in self.broker.listen(self.agent_id):
            if not self._running:
                break
            await self._dispatch(message)

    async def _dispatch(self, message: BaseMessage) -> None:
        match message.message_type:
            case MessageType.TASK_REQUEST:
                await self._handle_task(message)          # type: ignore[arg-type]
            case MessageType.ABORT:
                await self._handle_abort(message)         # type: ignore[arg-type]
            case MessageType.CLARIFICATION_REPLY:
                await self._handle_clarification_reply(message)
            case _:
                self.log.debug("Ignored message type: %s", message.message_type)

    # ── Task execution ────────────────────────────────────────────────────────

    async def _handle_task(self, request: TaskRequest) -> None:
        self.log.info(
            "Task received: skill=%s task_id=%s", request.skill_name, request.task_id
        )
        t0 = time.monotonic()

        # Kick off a heartbeat coroutine so Orchestrator sees liveness
        hb_task = asyncio.create_task(
            self._heartbeat(request.session_id, request.task_id)
        )

        try:
            with trace_span(
                name=f"{self.agent_id}.{request.skill_name}",
                agent_id=self.agent_id,
                session_id=request.session_id,
                task_id=request.task_id,
            ):
                output = await self.run_task(request)

            result = TaskResult(
                session_id=request.session_id,
                task_id=request.task_id,
                sender=self.agent_id,
                status=TaskStatus.DONE,
                output=output,
                latency_ms=int((time.monotonic() - t0) * 1000),
            )

        except Exception as exc:
            self.log.exception("Task %s failed: %s", request.task_id, exc)
            result = TaskResult(
                session_id=request.session_id,
                task_id=request.task_id,
                sender=self.agent_id,
                status=TaskStatus.FAILED,
                output={},
                error=str(exc),
                latency_ms=int((time.monotonic() - t0) * 1000),
            )
        finally:
            hb_task.cancel()

        await self.broker.publish(result)

    async def _handle_abort(self, abort: Abort) -> None:
        self.log.warning("Abort received: %s", abort.reason)
        await self.stop()

    async def _handle_clarification_reply(self, reply: BaseMessage) -> None:
        # Subclasses that issue ClarificationRequests override this
        self.log.debug("ClarificationReply received (unhandled in base): %s", reply.task_id)

    # ── Helpers available to subclasses ───────────────────────────────────────

    async def ask_for_clarification(
        self,
        session_id: str,
        task_id: str,
        question: str,
        context: str = "",
        options: list[str] | None = None,
    ) -> None:
        """
        Pause execution and request human input.
        The Orchestrator forwards this to the API caller.
        """
        msg = ClarificationRequest(
            session_id=session_id,
            task_id=task_id,
            sender=self.agent_id,
            question=question,
            context=context,
            options=options or [],
        )
        await self.broker.publish(msg)

    async def escalate(
        self,
        session_id: str,
        task_id: str,
        reason: str,
        context: dict[str, Any] | None = None,
        risk_level: RiskLevel = RiskLevel.HIGH,
    ) -> None:
        """Hard stop — human must intervene."""
        msg = EscalateToHuman(
            session_id=session_id,
            task_id=task_id,
            sender=self.agent_id,
            reason=reason,
            context=context or {},
            risk_level=risk_level,
        )
        await self.broker.publish(msg)

    async def _heartbeat(self, session_id: str, task_id: str) -> None:
        """Send a heartbeat every 10 s while a task is running."""
        try:
            pct = 0
            while True:
                await asyncio.sleep(10)
                pct = min(pct + 10, 90)
                hb = Heartbeat(
                    session_id=session_id,
                    task_id=task_id,
                    sender=self.agent_id,
                    progress_pct=pct,
                )
                await self.broker.publish(hb)
        except asyncio.CancelledError:
            pass
