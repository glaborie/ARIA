"""
api/routes.py
Phase 3 — full route implementations.

POST /run              Submit a research query → run_id
GET  /status/{run_id}  Poll status + partial/final result
POST /resume/{run_id}  Provide human clarification to unblock a waiting run
GET  /sessions         List recent runs
GET  /health           Redis ping + registry skill count
GET  /registry         All registered skills
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from pydantic import BaseModel, Field

from api.session_store import RunStatus, get_store

logger = logging.getLogger(__name__)
router = APIRouter()


# ── Request / Response models ─────────────────────────────────────────────────

class RunRequest(BaseModel):
    query:      str = Field(..., min_length=5, max_length=2000)
    session_id: str = ""        # optional: resume a prior session's memory context


class RunResponse(BaseModel):
    run_id:     str
    session_id: str
    status:     str
    message:    str


class StatusResponse(BaseModel):
    run_id:     str
    session_id: str
    status:     str
    result:     dict[str, Any] | None = None
    error:      str | None = None
    clarification_question: str | None = None
    clarification_options:  list[str]  = []
    created_at: str = ""
    updated_at: str = ""


class ResumeRequest(BaseModel):
    answer: str = Field(..., min_length=1)


class ResumeResponse(BaseModel):
    run_id:  str
    status:  str
    message: str


# ── Background task runner ────────────────────────────────────────────────────

async def _run_pipeline(run_id: str, query: str, session_id: str, request: Request) -> None:
    """
    Executes in a background task. Calls the Orchestrator and writes
    the result back to the SessionStore.
    """
    store        = get_store()
    orchestrator = request.app.state.orchestrator

    await store.update_status(run_id, RunStatus.RUNNING)

    async def on_clarification(msg) -> str:
        """Called by Orchestrator when an agent raises ClarificationRequest."""
        await store.set_clarification(
            run_id,
            question=msg.question,
            options=msg.options,
        )
        rec = await store.get(run_id)
        # Wait for the human to call /resume
        if rec and rec._clarification_event:
            await asyncio.wait_for(rec._clarification_event.wait(), timeout=300)
            rec._clarification_event.clear()
            return rec._clarification_answer or ""
        return ""

    try:
        report = await orchestrator.run(
            query=query,
            session_id=session_id,
            on_clarification=on_clarification,
        )
        await store.set_result(run_id, report)
        logger.info("run_id=%s DONE", run_id)

    except Exception as exc:
        logger.exception("Pipeline failed for run_id=%s: %s", run_id, exc)
        await store.set_error(run_id, str(exc))


# ── Routes ────────────────────────────────────────────────────────────────────

@router.post("/run", response_model=RunResponse, tags=["tasks"], status_code=202)
async def run_query(
    body: RunRequest,
    background_tasks: BackgroundTasks,
    request: Request,
) -> RunResponse:
    """
    Submit a research query.
    Returns immediately with a run_id — poll /status/{run_id} for progress.
    """
    store  = get_store()
    record = await store.create(query=body.query, session_id=body.session_id)

    background_tasks.add_task(
        _run_pipeline,
        run_id=record.run_id,
        query=body.query,
        session_id=record.session_id,
        request=request,
    )

    logger.info("Accepted run_id=%s query=%s", record.run_id, body.query[:60])
    return RunResponse(
        run_id=record.run_id,
        session_id=record.session_id,
        status=record.status,
        message="Query accepted — poll /status/{run_id} for progress",
    )


@router.get("/status/{run_id}", response_model=StatusResponse, tags=["tasks"])
async def task_status(run_id: str) -> StatusResponse:
    """Poll the status of a submitted run."""
    store  = get_store()
    record = await store.get(run_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"run_id '{run_id}' not found")

    return StatusResponse(
        run_id=record.run_id,
        session_id=record.session_id,
        status=record.status,
        result=record.result,
        error=record.error,
        clarification_question=record.clarification_question,
        clarification_options=record.clarification_options,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


@router.post("/resume/{run_id}", response_model=ResumeResponse, tags=["tasks"])
async def resume_task(run_id: str, body: ResumeRequest) -> ResumeResponse:
    """
    Provide a human answer to unblock a run that issued a ClarificationRequest.
    The run must be in 'waiting' status.
    """
    store   = get_store()
    success = await store.resolve_clarification(run_id, body.answer)
    if not success:
        rec = await store.get(run_id)
        if not rec:
            raise HTTPException(status_code=404, detail=f"run_id '{run_id}' not found")
        raise HTTPException(
            status_code=409,
            detail=f"run_id '{run_id}' is not waiting for clarification (status={rec.status})",
        )
    return ResumeResponse(
        run_id=run_id,
        status=RunStatus.RUNNING,
        message="Clarification received — run resuming",
    )


@router.get("/sessions", tags=["sessions"])
async def list_sessions(limit: int = 20) -> dict:
    """List recent runs with status summary."""
    store   = get_store()
    records = await store.list_recent(limit=limit)
    return {
        "count": len(records),
        "runs": [
            {
                "run_id":     r.run_id,
                "session_id": r.session_id,
                "query":      r.query[:100],
                "status":     r.status,
                "created_at": r.created_at,
                "updated_at": r.updated_at,
            }
            for r in records
        ],
    }


# ── Ops ───────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status:          str
    redis:           bool
    registry_skills: int
    workers:         list[str]


@router.get("/health", response_model=HealthResponse, tags=["ops"])
async def health(request: Request) -> HealthResponse:
    broker       = request.app.state.broker
    registry     = request.app.state.registry
    orchestrator = request.app.state.orchestrator

    redis_ok = await broker.ping()
    workers  = list(orchestrator._workers.keys())

    return HealthResponse(
        status="ok" if redis_ok else "degraded",
        redis=redis_ok,
        registry_skills=len(registry),
        workers=workers,
    )


@router.get("/registry", tags=["ops"])
async def registry_summary(request: Request) -> dict:
    registry = request.app.state.registry
    return {
        "summary": registry.summary(),
        "skills": [
            {
                "name":        s.name,
                "agent_id":    s.agent_id,
                "description": s.description,
                "risk_level":  s.risk_level,
                "tags":        list(s.tags),
            }
            for s in registry.all_skills()
        ],
    }
