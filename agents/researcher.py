"""
agents/researcher.py
ResearcherAgent — web search, RAG retrieval, and summarisation.

Flow for each task:
  1. Check long-term memory (Qdrant) for prior research on this topic
  2. Run Tavily web search
  3. Summarise combined results via LLM
  4. Store summary back into long-term memory
"""
from __future__ import annotations

import logging
import os
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from agents.base import BaseAgent
from bus.messages import TaskRequest
from memory.longterm import LongTermMemory
from skills.registry import SkillRegistry
from skills.researcher_skills import RESEARCHER_SKILLS
from tools.rag import retrieve
from tools.search import web_search

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are the Researcher agent in ARIA, a multi-agent research assistant.
Your job is to synthesise web search results and retrieved documents into a clear, \
factual summary with cited sources. Be concise. Prioritise recent, authoritative sources.
Always list sources at the end. Never fabricate citations."""


def _llm() -> ChatOpenAI:
    return ChatOpenAI(
        model="aria/fast",
        base_url=os.getenv("OPENAI_API_BASE", "http://litellm:4000/v1"),
        api_key=os.getenv("OPENAI_API_KEY", "sk-aria-master"),
        temperature=0.1,
        max_completion_tokens=2000,
    )


class ResearcherAgent(BaseAgent):

    agent_id = "researcher"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._memory = LongTermMemory()
        self._memory_connected = False

    async def _ensure_memory(self) -> None:
        if not self._memory_connected:
            try:
                await self._memory.connect()
                self._memory_connected = True
            except Exception as exc:
                logger.warning("Long-term memory unavailable: %s", exc)

    def register_skills(self, registry: SkillRegistry) -> None:
        registry.register_many(RESEARCHER_SKILLS)

    # ── Task dispatcher ───────────────────────────────────────────────────────

    async def run_task(self, request: TaskRequest) -> dict[str, Any]:
        await self._ensure_memory()
        match request.skill_name:
            case "web_search":
                return await self._web_search(request.payload)
            case "rag_retrieve":
                return await self._rag_retrieve(request.payload)
            case "summarise":
                return await self._summarise(request.payload)
            case _:
                raise ValueError(f"Unknown skill: {request.skill_name}")

    # ── Skill implementations ─────────────────────────────────────────────────

    async def _web_search(self, payload: dict[str, Any]) -> dict[str, Any]:
        query       = payload["query"]
        max_results = payload.get("max_results", 5)
        recency     = payload.get("recency_days", 90)

        # Check long-term memory first — avoid redundant searches
        if self._memory_connected:
            cached = await self._memory.recall(query, top_k=2)
            if cached and cached[0]["score"] > 0.85:
                self.log.info("Memory hit for '%s' (score=%.2f)", query, cached[0]["score"])
                return {
                    "results":    [],
                    "summary":    cached[0]["content"],
                    "sources":    [c["metadata"].get("source", "") for c in cached],
                    "query_used": query,
                    "from_memory": True,
                }

        result = await web_search(query, max_results=max_results, recency_days=recency)

        # Store summary in long-term memory for future reuse
        if self._memory_connected and result.get("summary"):
            await self._memory.store(
                content=result["summary"],
                topic=query,
                metadata={"source": result["sources"][0] if result["sources"] else "", "skill": "web_search"},
            )

        return result

    async def _rag_retrieve(self, payload: dict[str, Any]) -> dict[str, Any]:
        return await retrieve(
            query=payload["query"],
            collection=payload.get("collection"),
            top_k=payload.get("top_k", 5),
            score_threshold=payload.get("score_threshold", 0.6),
        )

    async def _summarise(self, payload: dict[str, Any]) -> dict[str, Any]:
        documents = payload["documents"]
        focus     = payload.get("focus", "")
        max_words = payload.get("max_words", 300)

        if not documents:
            return {"summary": "", "key_findings": [], "sources_used": []}

        # Build context from document list
        doc_text = "\n\n".join(
            f"[{i+1}] {d.get('text', d.get('snippet', d.get('content', str(d))))}"
            for i, d in enumerate(documents)
        )
        focus_instruction = f" Focus specifically on: {focus}." if focus else ""

        messages = [
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Summarise the following sources in ≤{max_words} words.{focus_instruction}\n"
                f"End with a 'Key findings' bullet list and a 'Sources' list.\n\n{doc_text}"
            )),
        ]

        response  = await _llm().ainvoke(messages)
        raw_text  = response.content

        # Parse key findings (lines starting with - or *)
        lines        = raw_text.split("\n")
        findings     = [l.lstrip("-* ").strip() for l in lines if l.strip().startswith(("-", "*"))]
        sources_used = list({d.get("url", d.get("source", "")) for d in documents if d.get("url") or d.get("source")})

        return {
            "summary":      raw_text,
            "key_findings": findings[:5],
            "sources_used": sources_used,
        }
