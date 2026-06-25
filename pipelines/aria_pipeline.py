"""
ARIA Research Pipeline for OpenWebUI.

Exposes the ARIA multi-agent research system as a selectable model
in the OpenWebUI chat dropdown. POSTs the user message to the ARIA
FastAPI service, polls until done, and streams the markdown result.
"""
from __future__ import annotations

import os
import time
from typing import Any, Generator, Iterator

import httpx
from pydantic import BaseModel


class Pipeline:
    class Valves(BaseModel):
        aria_base_url: str = "http://aria-api:8000"
        poll_interval: float = 2.0
        timeout_seconds: float = 300.0

    def __init__(self) -> None:
        self.id = "aria-research"
        self.name = "ARIA Research"
        self.valves = self.Valves(
            aria_base_url=os.getenv("ARIA_BASE_URL", "http://aria-api:8000"),
            poll_interval=float(os.getenv("ARIA_POLL_INTERVAL", "2.0")),
            timeout_seconds=float(os.getenv("ARIA_TIMEOUT", "300.0")),
        )

    async def on_startup(self) -> None:
        print(f"[ARIA] Pipeline starting — API at {self.valves.aria_base_url}")

    async def on_shutdown(self) -> None:
        print("[ARIA] Pipeline shutting down")

    def pipe(
        self,
        user_message: str,
        model_id: str,  # noqa: ARG002
        messages: list[dict[str, Any]],  # noqa: ARG002
        body: dict[str, Any],  # noqa: ARG002
    ) -> Iterator[str]:
        """Stream ARIA research result back to OpenWebUI."""
        yield from self._run_research(user_message)

    def _run_research(self, query: str) -> Generator[str, None, None]:
        base = self.valves.aria_base_url
        deadline = time.monotonic() + self.valves.timeout_seconds

        yield f"**ARIA Research** — processing query…\n\n"

        try:
            with httpx.Client(timeout=30.0) as client:
                # Submit run
                resp = client.post(f"{base}/run", json={"query": query})
                resp.raise_for_status()
                run_id: str = resp.json()["run_id"]
                yield f"*Run ID: `{run_id}`*\n\n"

                # Poll until done
                dots = 0
                while time.monotonic() < deadline:
                    time.sleep(self.valves.poll_interval)
                    status_resp = client.get(f"{base}/status/{run_id}")
                    status_resp.raise_for_status()
                    data = status_resp.json()
                    status = data.get("status", "pending")

                    if status == "done":
                        result = data.get("result", {})
                        markdown = result.get("markdown", "")
                        if not markdown:
                            # Fallback: render sections manually
                            markdown = _render_fallback(result)
                        yield markdown
                        return

                    if status == "failed":
                        error = data.get("error", "Unknown error")
                        yield f"\n\n**Error:** {error}"
                        return

                    # Progress indicator (every 5 polls)
                    dots += 1
                    if dots % 5 == 0:
                        elapsed = int(time.monotonic() - (deadline - self.valves.timeout_seconds))
                        yield f"*Still working… ({elapsed}s)*\n"

                yield "\n\n**Timeout:** ARIA did not finish within the time limit."

        except httpx.HTTPStatusError as exc:
            yield f"\n\n**HTTP Error {exc.response.status_code}:** {exc.response.text}"
        except Exception as exc:
            yield f"\n\n**Error:** {exc}"


def _render_fallback(result: dict[str, Any]) -> str:
    """Render a basic markdown report when 'markdown' key is absent."""
    lines: list[str] = []
    title = result.get("title", "Research Report")
    lines.append(f"# {title}\n")
    for section in result.get("sections", []):
        if isinstance(section, dict):
            lines.append(f"## {section.get('title', section.get('section_type', 'Section'))}\n")
            lines.append(section.get("content", ""))
            lines.append("")
    citations = result.get("all_citations", [])
    if citations:
        lines.append("\n## Sources\n")
        for i, url in enumerate(citations, 1):
            lines.append(f"{i}. {url}")
    return "\n".join(lines)
