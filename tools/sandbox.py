"""
tools/sandbox.py
E2B secure Python sandbox wrapper.

E2B spins an ephemeral microVM in the cloud — no local subprocess risk.
Falls back to a restricted local exec when E2B_API_KEY is absent (dev/test).

WARNING: The local fallback uses exec() with a restricted globals dict.
         It is NOT a security boundary. Use only for offline development.
         Production must use E2B.
"""
from __future__ import annotations

import base64
import io
import logging
import os
import textwrap
from typing import Any

logger = logging.getLogger(__name__)

_DANGEROUS_PATTERNS = [
    "import os", "import sys", "import subprocess",
    "import shutil", "__import__", "eval(", "exec(",
    "open(", "file(", "socket", "urllib", "requests",
    "rmdir", "remove(", "unlink(", "chmod",
]


def _safety_check(code: str) -> list[str]:
    """Return list of dangerous patterns found. Empty = safe to proceed."""
    return [p for p in _DANGEROUS_PATTERNS if p in code]


async def run_python(
    code: str,
    timeout_seconds: int = 30,
    packages: list[str] | None = None,
) -> dict[str, Any]:
    """
    Execute Python code in E2B sandbox.

    Returns:
        {
            "stdout":    str,
            "stderr":    str,
            "exit_code": int,
            "files":     [{"name": str, "base64": str}, ...],
            "error":     str | None,
        }
    """
    # Always check for obviously dangerous patterns before sending to sandbox
    flags = _safety_check(code)
    if flags:
        logger.warning("Sandbox safety check flagged: %s", flags)
        # Log and warn but still send to E2B — the sandbox is the hard boundary.
        # We alert the Orchestrator via the error field if truly blocked.

    api_key = os.getenv("E2B_API_KEY", "")
    if api_key:
        return await _run_e2b(code, timeout_seconds, packages or [], api_key)
    else:
        logger.warning("E2B_API_KEY not set — using restricted local fallback")
        return _run_local_fallback(code)


async def _run_e2b(
    code: str,
    timeout_seconds: int,
    packages: list[str],
    api_key: str,
) -> dict[str, Any]:
    try:
        from e2b_code_interpreter import Sandbox

        sbx = Sandbox(api_key=api_key, timeout=timeout_seconds + 5)

        # Install requested packages first
        for pkg in packages:
            sbx.commands.run(f"pip install -q {pkg}")

        execution = sbx.run_code(code, timeout=timeout_seconds)

        # Collect text outputs
        stdout_parts, stderr_parts = [], []
        files: list[dict] = []

        for out in execution.logs.stdout:
            stdout_parts.append(str(out))
        for err in execution.logs.stderr:
            stderr_parts.append(str(err))

        # Collect any generated files (charts, CSVs, etc.)
        for result in execution.results:
            if hasattr(result, "png") and result.png:
                files.append({"name": "output.png", "base64": result.png})
            elif hasattr(result, "jpeg") and result.jpeg:
                files.append({"name": "output.jpg", "base64": result.jpeg})
            elif hasattr(result, "text") and result.text:
                stdout_parts.append(result.text)

        sbx.kill()

        return {
            "stdout":    "\n".join(stdout_parts),
            "stderr":    "\n".join(stderr_parts),
            "exit_code": 0 if not execution.error else 1,
            "files":     files,
            "error":     str(execution.error) if execution.error else None,
        }

    except Exception as exc:
        logger.exception("E2B execution error: %s", exc)
        return {
            "stdout":    "",
            "stderr":    str(exc),
            "exit_code": 1,
            "files":     [],
            "error":     str(exc),
        }


def _run_local_fallback(code: str) -> dict[str, Any]:
    """
    Heavily restricted local exec — development only.
    Blocks filesystem, network, and subprocess imports.
    """
    dangerous = _safety_check(code)
    if dangerous:
        return {
            "stdout":    "",
            "stderr":    f"Blocked by local safety check: {dangerous}",
            "exit_code": 1,
            "files":     [],
            "error":     f"Dangerous patterns detected: {dangerous}",
        }

    stdout_capture = io.StringIO()
    safe_globals = {
        "__builtins__": {
            "print": lambda *a, **kw: stdout_capture.write(" ".join(str(x) for x in a) + "\n"),
            "len": len, "range": range, "enumerate": enumerate,
            "zip": zip, "map": map, "filter": filter,
            "list": list, "dict": dict, "set": set, "tuple": tuple,
            "str": str, "int": int, "float": float, "bool": bool,
            "round": round, "abs": abs, "sum": sum, "min": min, "max": max,
            "sorted": sorted, "reversed": reversed,
        }
    }
    try:
        exec(textwrap.dedent(code), safe_globals)  # noqa: S102
        return {
            "stdout":    stdout_capture.getvalue(),
            "stderr":    "",
            "exit_code": 0,
            "files":     [],
            "error":     None,
        }
    except Exception as exc:
        return {
            "stdout":    stdout_capture.getvalue(),
            "stderr":    str(exc),
            "exit_code": 1,
            "files":     [],
            "error":     str(exc),
        }
