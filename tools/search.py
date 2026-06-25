"""
tools/search.py
Tavily web search wrapper.

Returns normalised results list + LLM-generated summary via LiteLLM.
Falls back to a mock result set when TAVILY_API_KEY is absent (dev/test).
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_MOCK_RESULTS = [
    {
        "title": "[MOCK] Agentic AI trends 2026",
        "url": "https://example.com/mock-1",
        "snippet": "Mock result — set TAVILY_API_KEY for real search.",
        "score": 0.9,
    },
    {
        "title": "[MOCK] Harness engineering survey",
        "url": "https://example.com/mock-2",
        "snippet": "Mock result — set TAVILY_API_KEY for real search.",
        "score": 0.8,
    },
]


async def web_search(
    query: str,
    max_results: int = 5,
    recency_days: int = 90,
) -> dict[str, Any]:
    """
    Search the web via Tavily and return ranked results + summary.

    Returns:
        {
            "results":  [{"title", "url", "snippet", "score"}, ...],
            "summary":  str,
            "sources":  [url, ...],
            "query_used": str,
        }
    """
    api_key = os.getenv("TAVILY_API_KEY", "")
    if not api_key:
        logger.warning("TAVILY_API_KEY not set — returning mock results")
        return {
            "results": _MOCK_RESULTS[:max_results],
            "summary": "Mock summary (no API key configured).",
            "sources": [r["url"] for r in _MOCK_RESULTS[:max_results]],
            "query_used": query,
        }

    from tavily import AsyncTavilyClient
    client = AsyncTavilyClient(api_key=api_key)

    if not recency_days:
        days_filter = None
    elif recency_days <= 1:
        days_filter = "day"
    elif recency_days <= 7:
        days_filter = "week"
    elif recency_days <= 31:
        days_filter = "month"
    else:
        days_filter = "year"
    search_kwargs: dict = {
        "query": query,
        "max_results": max_results,
        "search_depth": "advanced",
        "include_answer": True,
    }
    if days_filter:
        search_kwargs["time_range"] = days_filter
    resp = await client.search(**search_kwargs)

    results = [
        {
            "title":   r.get("title", ""),
            "url":     r.get("url", ""),
            "snippet": r.get("content", ""),
            "score":   round(r.get("score", 0.0), 3),
        }
        for r in resp.get("results", [])
    ]

    # Tavily includes a pre-generated answer — use it as the summary
    summary = resp.get("answer") or _fallback_summary(query, results)

    return {
        "results":    results,
        "summary":    summary,
        "sources":    [r["url"] for r in results],
        "query_used": query,
    }


def _fallback_summary(query: str, results: list[dict]) -> str:
    snippets = " ".join(r["snippet"][:200] for r in results[:3])
    return f"Search results for '{query}': {snippets}"
