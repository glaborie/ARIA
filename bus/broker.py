"""
bus/broker.py
Redis pub/sub broker for A2A message passing.

Each agent subscribes to its own channel:  aria:{agent_id}
Orchestrator subscribes to:               aria:orchestrator
Broadcast channel for all agents:         aria:broadcast

Usage:
    broker = RedisBroker.from_env()
    await broker.connect()

    # publish
    await broker.publish(msg)               # routes to msg.target_agent
    await broker.broadcast(msg)             # sends to all agents

    # subscribe (async generator)
    async for message in broker.listen("researcher"):
        handle(message)
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator

import redis.asyncio as aioredis

from bus.messages import BaseMessage, TaskRequest, deserialise

logger = logging.getLogger(__name__)

CHANNEL_PREFIX    = "aria"
BROADCAST_CHANNEL = f"{CHANNEL_PREFIX}:broadcast"


def _channel(agent_id: str) -> str:
    return f"{CHANNEL_PREFIX}:{agent_id}"


class RedisBroker:
    """
    Thin async wrapper around Redis pub/sub.
    One instance per agent process; call connect() before use.
    """

    def __init__(self, redis_url: str = "redis://localhost:6379/0") -> None:
        self._url = redis_url
        self._client: aioredis.Redis | None = None
        self._pubsub: aioredis.client.PubSub | None = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    @classmethod
    def from_env(cls) -> "RedisBroker":
        import os
        url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
        return cls(redis_url=url)

    async def connect(self) -> None:
        self._client = aioredis.from_url(
            self._url,
            decode_responses=True,
            socket_keepalive=True,
        )
        await self._client.ping()
        self._pubsub = self._client.pubsub(ignore_subscribe_messages=True)
        logger.info("RedisBroker connected to %s", self._url)

    async def close(self) -> None:
        if self._pubsub:
            await self._pubsub.close()
        if self._client:
            await self._client.aclose()
        logger.info("RedisBroker closed")

    # ── Publish ───────────────────────────────────────────────────────────────

    async def publish(self, message: BaseMessage) -> int:
        """
        Route a message to the correct agent channel.
        For TaskRequest, routes to message.target_agent.
        All other messages route to 'orchestrator'.
        """
        assert self._client, "Call connect() first"

        if isinstance(message, TaskRequest):
            channel = _channel(message.target_agent)
        else:
            channel = _channel("orchestrator")

        raw = message.to_json()
        receivers = await self._client.publish(channel, raw)
        logger.debug("Published %s → %s (%d receivers)", message.message_type, channel, receivers)
        return receivers

    async def publish_to(self, agent_id: str, message: BaseMessage) -> int:
        """Publish directly to a named agent channel (bypasses routing logic)."""
        assert self._client, "Call connect() first"
        channel = _channel(agent_id)
        raw = message.to_json()
        receivers = await self._client.publish(channel, raw)
        logger.debug("Published %s → %s (%d receivers)", message.message_type, channel, receivers)
        return receivers

    async def broadcast(self, message: BaseMessage) -> int:
        """Publish to the broadcast channel — all subscribed agents receive it."""
        assert self._client, "Call connect() first"
        raw = message.to_json()
        receivers = await self._client.publish(BROADCAST_CHANNEL, raw)
        logger.debug("Broadcast %s (%d receivers)", message.message_type, receivers)
        return receivers

    # ── Subscribe ─────────────────────────────────────────────────────────────

    async def listen(
        self,
        agent_id: str,
        *,
        include_broadcast: bool = True,
        timeout_s: float = 30.0,
    ) -> AsyncGenerator[BaseMessage, None]:
        """
        Async generator that yields typed messages for agent_id.
        Subscribes to aria:{agent_id} and optionally aria:broadcast.
        Yields None on timeout (allows caller to run heartbeat logic).
        """
        assert self._pubsub, "Call connect() first"

        channels = [_channel(agent_id)]
        if include_broadcast:
            channels.append(BROADCAST_CHANNEL)

        await self._pubsub.subscribe(*channels)
        logger.info("Agent '%s' subscribed to: %s", agent_id, channels)

        try:
            while True:
                raw = await asyncio.wait_for(
                    self._pubsub.get_message(ignore_subscribe_messages=True),
                    timeout=timeout_s,
                )
                if raw is None:
                    continue
                try:
                    msg = deserialise(raw["data"])
                    yield msg
                except Exception as exc:
                    logger.warning("Failed to deserialise message: %s | %s", exc, raw)
        except asyncio.TimeoutError:
            return
        finally:
            await self._pubsub.unsubscribe(*channels)

    # ── Key-value store (session scratch-pad) ─────────────────────────────────
    # Agents can stash small state blobs without going through the message bus.

    async def kv_set(self, key: str, value: str, ttl_s: int = 3600) -> None:
        assert self._client
        await self._client.setex(f"aria:kv:{key}", ttl_s, value)

    async def kv_get(self, key: str) -> str | None:
        assert self._client
        return await self._client.get(f"aria:kv:{key}")

    async def kv_delete(self, key: str) -> None:
        assert self._client
        await self._client.delete(f"aria:kv:{key}")

    # ── Health ────────────────────────────────────────────────────────────────

    async def ping(self) -> bool:
        try:
            assert self._client
            await self._client.ping()
            return True
        except Exception:
            return False
