"""
memory/session.py
LangGraph Redis checkpointer — persists agent graph state across turns.

Drop-in replacement for LangGraph's in-memory checkpointer.
Uses Redis key: aria:checkpoint:{thread_id}:{checkpoint_id}
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

try:
    from langgraph.checkpoint.redis import RedisSaver
    LANGGRAPH_REDIS_AVAILABLE = True
except ImportError:
    RedisSaver = None
    LANGGRAPH_REDIS_AVAILABLE = False
    logger.warning("langgraph-checkpoint-redis not installed — using in-memory fallback")


def get_checkpointer():
    """
    Return a LangGraph checkpointer backed by Redis.
    Falls back to MemorySaver if Redis is unavailable (test environments).
    """
    if LANGGRAPH_REDIS_AVAILABLE:
        redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        logger.info("Using RedisSaver checkpointer: %s", redis_url)
        return RedisSaver.from_conn_string(redis_url)

    # Fallback: in-memory (state lost on restart)
    from langgraph.checkpoint.memory import MemorySaver
    logger.warning("Using MemorySaver — state will not survive restarts")
    return MemorySaver()
