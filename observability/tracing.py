"""
observability/tracing.py
Langfuse span wrappers.

Usage:
    # As a context manager
    with trace_span("researcher.web_search", agent_id="researcher", session_id=sid, task_id=tid):
        result = do_work()

    # As a decorator
    @trace_span("analyst.run_python")
    async def run_python(self, ...): ...
"""

from __future__ import annotations

import functools
import logging
import os
from contextlib import contextmanager
from typing import Any, Generator

logger = logging.getLogger(__name__)

# Langfuse client is optional at import time — fails gracefully if not configured
try:
    from contextlib import nullcontext

    from langfuse import Langfuse
    from langfuse._client.propagation import propagate_attributes
    _lf = Langfuse(
        public_key=os.getenv("LANGFUSE_PUBLIC_KEY", "pk-lf-local"),
        secret_key=os.getenv("LANGFUSE_SECRET_KEY", "sk-lf-local"),
        host=os.getenv("LANGFUSE_HOST", "http://localhost:3000"),
    )
    LANGFUSE_ENABLED = True
    logger.info("Langfuse tracing enabled")
except Exception as exc:
    _lf = None
    LANGFUSE_ENABLED = False
    logger.warning("Langfuse not available — tracing disabled: %s", exc)


@contextmanager
def trace_span(
    name: str,
    *,
    agent_id: str = "",
    session_id: str = "",
    task_id: str = "",
    metadata: dict[str, Any] | None = None,
) -> Generator[Any, None, None]:
    """
    Context manager that creates a Langfuse span for the enclosed block.
    No-ops gracefully if Langfuse is unavailable.
    """
    if not LANGFUSE_ENABLED or _lf is None:
        yield None
        return

    session_ctx = (
        propagate_attributes(session_id=session_id) if session_id else nullcontext()
    )
    with session_ctx, _lf.start_as_current_observation(
        as_type="span",
        name=name,
        metadata={
            "agent_id": agent_id,
            "task_id": task_id,
            **(metadata or {}),
        },
    ) as span:
        try:
            yield span
        except Exception as exc:
            span.update(level="ERROR", status_message=str(exc))
            raise
        finally:
            _lf.flush()


def log_cost(
    *,
    session_id: str,
    query: str,
    tokens_used: int,
    budget_tokens: int,
    task_count: int,
    failed_count: int,
) -> None:
    """
    Log session-level cost/budget data to MLflow. No-ops if MLflow isn't reachable
    so a missing tracking server never breaks the orchestration pipeline.
    """
    try:
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
        mlflow.set_experiment("aria-cost-budget")
        with mlflow.start_run(run_name=session_id):
            mlflow.log_param("query", query[:200])
            mlflow.log_metric("tokens_used", tokens_used)
            mlflow.log_metric("budget_tokens", budget_tokens)
            mlflow.log_metric("budget_exceeded", int(tokens_used >= budget_tokens))
            mlflow.log_metric("task_count", task_count)
            mlflow.log_metric("failed_count", failed_count)
    except Exception as exc:
        logger.warning("MLflow cost logging failed (%s) — continuing without it", exc)


def trace_span_decorator(name: str | None = None, **kwargs: Any):
    """
    Decorator version of trace_span.
    Works on both sync and async functions.

        @trace_span_decorator("researcher.web_search", agent_id="researcher")
        async def web_search(self, ...): ...
    """
    def decorator(fn):
        span_name = name or fn.__qualname__

        @functools.wraps(fn)
        async def async_wrapper(*args, **kw):
            with trace_span(span_name, **kwargs):
                return await fn(*args, **kw)

        @functools.wraps(fn)
        def sync_wrapper(*args, **kw):
            with trace_span(span_name, **kwargs):
                return fn(*args, **kw)

        import asyncio
        return async_wrapper if asyncio.iscoroutinefunction(fn) else sync_wrapper

    return decorator
