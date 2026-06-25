"""
bus/messages.py
Typed message contracts for agent-to-agent (A2A) communication over Redis pub/sub.
All messages serialise to JSON; all fields are validated by Pydantic.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


# ── Enumerations ──────────────────────────────────────────────────────────────

class MessageType(str, Enum):
    TASK_REQUEST          = "task_request"
    TASK_RESULT           = "task_result"
    CLARIFICATION_REQUEST = "clarification_request"
    CLARIFICATION_REPLY   = "clarification_reply"
    ESCALATE_TO_HUMAN     = "escalate_to_human"
    HEARTBEAT             = "heartbeat"
    ABORT                 = "abort"


class TaskStatus(str, Enum):
    PENDING  = "pending"
    RUNNING  = "running"
    DONE     = "done"
    FAILED   = "failed"
    ABORTED  = "aborted"
    WAITING  = "waiting"   # paused, awaiting human clarification


class RiskLevel(str, Enum):
    LOW    = "low"
    MEDIUM = "medium"
    HIGH   = "high"


# ── Base ──────────────────────────────────────────────────────────────────────

class BaseMessage(BaseModel):
    """All A2A messages share this envelope."""
    message_id:   str = Field(default_factory=lambda: str(uuid.uuid4()))
    message_type: MessageType
    session_id:   str
    task_id:      str
    sender:       str                        # agent_id of the emitting agent
    timestamp:    datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    model_config = {"use_enum_values": True}

    def to_json(self) -> str:
        return self.model_dump_json()

    @classmethod
    def from_json(cls, raw: str | bytes) -> "BaseMessage":
        return cls.model_validate_json(raw)


# ── Task lifecycle ────────────────────────────────────────────────────────────

class TaskRequest(BaseMessage):
    """Orchestrator → worker agent. One atomic task from the plan DAG."""
    message_type: MessageType = MessageType.TASK_REQUEST

    skill_name:    str                       # matches SkillSpec.name in registry
    target_agent:  str                       # agent_id that should handle this
    payload:       dict[str, Any]            # skill-specific input
    priority:      int = 0                   # higher = more urgent
    depends_on:    list[str] = Field(default_factory=list)  # task_ids
    risk_level:    RiskLevel = RiskLevel.LOW
    budget_tokens: int | None = None         # hard token cap; None = no cap


class TaskResult(BaseMessage):
    """Worker agent → Orchestrator. Outcome of a completed or failed task."""
    message_type: MessageType = MessageType.TASK_RESULT

    status:      TaskStatus
    output:      dict[str, Any]              # skill-specific output
    error:       str | None = None           # populated if status == FAILED
    tokens_used: int = 0
    latency_ms:  int = 0
    sources:     list[str] = Field(default_factory=list)


# ── Human-in-the-loop ─────────────────────────────────────────────────────────

class ClarificationRequest(BaseMessage):
    """Any agent → Orchestrator → API caller. Pauses the task DAG."""
    message_type: MessageType = MessageType.CLARIFICATION_REQUEST

    question: str
    context:  str = ""
    options:  list[str] = Field(default_factory=list)


class ClarificationReply(BaseMessage):
    """API caller → Orchestrator → blocked agent. Resumes the paused DAG."""
    message_type: MessageType = MessageType.CLARIFICATION_REPLY

    answer:                    str
    original_clarification_id: str


class EscalateToHuman(BaseMessage):
    """Any agent → Orchestrator. Hard stop — higher severity than ClarificationRequest."""
    message_type: MessageType = MessageType.ESCALATE_TO_HUMAN

    reason:     str
    context:    dict[str, Any] = Field(default_factory=dict)
    risk_level: RiskLevel = RiskLevel.HIGH


# ── Operational ───────────────────────────────────────────────────────────────

class Heartbeat(BaseMessage):
    """Agent → bus. Confirms liveness during long-running tasks."""
    message_type: MessageType = MessageType.HEARTBEAT
    progress_pct: int = 0


class Abort(BaseMessage):
    """Orchestrator → any agent. Hard cancel."""
    message_type: MessageType = MessageType.ABORT
    reason: str = ""


# ── Deserialiser factory ──────────────────────────────────────────────────────

MESSAGE_TYPE_MAP: dict[MessageType, type[BaseMessage]] = {
    MessageType.TASK_REQUEST:          TaskRequest,
    MessageType.TASK_RESULT:           TaskResult,
    MessageType.CLARIFICATION_REQUEST: ClarificationRequest,
    MessageType.CLARIFICATION_REPLY:   ClarificationReply,
    MessageType.ESCALATE_TO_HUMAN:     EscalateToHuman,
    MessageType.HEARTBEAT:             Heartbeat,
    MessageType.ABORT:                 Abort,
}


def deserialise(raw: str | bytes) -> BaseMessage:
    """Read message_type from the envelope, then re-parse into the concrete class."""
    import json
    envelope = json.loads(raw)
    msg_type = MessageType(envelope["message_type"])
    cls = MESSAGE_TYPE_MAP[msg_type]
    return cls.model_validate(envelope)
