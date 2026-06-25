"""
api/main.py
FastAPI app — startup wires up broker, registry, and Orchestrator.
"""
from __future__ import annotations

import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from agents.orchestrator import OrchestratorAgent
from bus.broker import RedisBroker
from skills.registry import get_registry

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)

app = FastAPI(
    title="ARIA",
    description="Autonomous Research & Intelligence Assistant — multi-agent research pipeline",
    version="0.3.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.on_event("startup")
async def startup() -> None:
    log = logging.getLogger("aria.api")

    # 1. Connect to Redis
    broker = RedisBroker.from_env()
    await broker.connect()
    app.state.broker = broker

    # 2. Skill registry
    registry = get_registry()
    app.state.registry = registry

    # 3. Orchestrator + workers
    orchestrator = OrchestratorAgent(broker=broker, registry=registry)
    orchestrator.init_workers()
    app.state.orchestrator = orchestrator

    log.info(
        "ARIA API v0.3.0 ready — %d skills across %d agents",
        len(registry),
        len(orchestrator._workers),
    )


@app.on_event("shutdown")
async def shutdown() -> None:
    await app.state.broker.close()


@app.get("/", tags=["ops"])
async def root():
    return {
        "name":    "ARIA",
        "version": "0.3.0",
        "docs":    "/docs",
        "health":  "/health",
    }
