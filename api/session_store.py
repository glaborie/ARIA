"""
api/session_store.py
In-process session store for tracking task state across /run → /status → /resume.

Backed by a dict in dev; swap to Redis hash in prod with the RedisSessionStore.
All values are JSON-serialisable so they can be persisted transparently.
"""
from __future__ import annotations

import asyncio
import json
import os
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class RunStatus(str, Enum):
    QUEUED    = "queued"
    RUNNING   = "running"
    WAITING   = "waiting"    # paused, awaiting clarification
    DONE      = "done"
    FAILED    = "failed"


class RunRecord(BaseModel):
    """State for one /run invocation."""
    run_id:         str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id:     str = ""
    query:          str = ""
    status:         RunStatus = RunStatus.QUEUED
    created_at:     str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at:     str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    result:         dict[str, Any] | None = None
    error:          str | None = None
    # Human-in-the-loop
    clarification_question: str | None = None
    clarification_options:  list[str]  = Field(default_factory=list)
    # asyncio event to wake the waiting run() coroutine
    _clarification_event:   Any = None      # asyncio.Event — not serialised
    _clarification_answer:  str | None = None

    model_config = {"arbitrary_types_allowed": True}

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc).isoformat()


class SessionStore:
    """Thread-safe in-process store. One instance per FastAPI app."""

    def __init__(self) -> None:
        self._runs:  dict[str, RunRecord] = {}
        self._lock = asyncio.Lock()

    async def create(self, query: str, session_id: str = "") -> RunRecord:
        record = RunRecord(
            session_id=session_id or str(uuid.uuid4()),
            query=query,
            status=RunStatus.QUEUED,
        )
        record._clarification_event = asyncio.Event()
        async with self._lock:
            self._runs[record.run_id] = record
        return record

    async def get(self, run_id: str) -> RunRecord | None:
        return self._runs.get(run_id)

    async def update_status(self, run_id: str, status: RunStatus) -> None:
        async with self._lock:
            if rec := self._runs.get(run_id):
                rec.status = status
                rec.touch()

    async def set_result(self, run_id: str, result: dict[str, Any]) -> None:
        async with self._lock:
            if rec := self._runs.get(run_id):
                rec.result = result
                rec.status = RunStatus.DONE
                rec.touch()

    async def set_error(self, run_id: str, error: str) -> None:
        async with self._lock:
            if rec := self._runs.get(run_id):
                rec.error  = error
                rec.status = RunStatus.FAILED
                rec.touch()

    async def set_clarification(
        self, run_id: str, question: str, options: list[str]
    ) -> None:
        async with self._lock:
            if rec := self._runs.get(run_id):
                rec.clarification_question = question
                rec.clarification_options  = options
                rec.status = RunStatus.WAITING
                rec.touch()

    async def resolve_clarification(self, run_id: str, answer: str) -> bool:
        """Provide a human answer to a waiting run. Returns False if run not found."""
        async with self._lock:
            rec = self._runs.get(run_id)
            if not rec or rec.status != RunStatus.WAITING:
                return False
            rec._clarification_answer = answer
            rec.clarification_question = None
            rec.status = RunStatus.RUNNING
            rec.touch()
        if rec._clarification_event:
            rec._clarification_event.set()
        return True

    async def list_recent(self, limit: int = 20) -> list[RunRecord]:
        return sorted(
            self._runs.values(),
            key=lambda r: r.created_at,
            reverse=True,
        )[:limit]


# ── Singleton ─────────────────────────────────────────────────────────────────
_store: SessionStore | None = None

def get_store() -> SessionStore:
    global _store
    if _store is None:
        _store = SessionStore()
    return _store
