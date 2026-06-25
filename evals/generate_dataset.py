"""
evals/generate_dataset.py
One-shot dataset generator — run manually, commit output.

Calls ARIA /run on the seed queries in qa_pairs.json and captures
FullReport output as ground truth reference sections.

Usage:
    ARIA_BASE_URL=http://localhost:8000 python evals/generate_dataset.py
    ARIA_BASE_URL=http://localhost:8000 python evals/generate_dataset.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import httpx

EVALS_DIR     = Path(__file__).parent
QA_PAIRS_PATH = EVALS_DIR / "datasets" / "qa_pairs.json"
ARIA_BASE_URL = os.getenv("ARIA_BASE_URL", "http://localhost:8000")
POLL_INTERVAL = 5
MAX_WAIT      = 300


def _submit_query(client: httpx.Client, query: str) -> str:
    resp = client.post("/run", json={"query": query})
    resp.raise_for_status()
    return resp.json()["run_id"]


def _poll_until_done(client: httpx.Client, run_id: str) -> dict:
    deadline = time.time() + MAX_WAIT
    while time.time() < deadline:
        resp = client.get(f"/status/{run_id}")
        resp.raise_for_status()
        data   = resp.json()
        status = data["status"]
        if status == "completed":
            return data["result"]
        if status == "failed":
            raise RuntimeError(f"Run {run_id} failed: {data.get('error')}")
        print(f"  [{run_id[:8]}] status={status} — waiting {POLL_INTERVAL}s...")
        time.sleep(POLL_INTERVAL)
    raise TimeoutError(f"Run {run_id} did not complete within {MAX_WAIT}s")


def _report_to_reference(result: dict) -> tuple[list[dict], list[str]]:
    sections  = result.get("sections", [])
    citations = result.get("all_citations", [])
    ref_sections = [
        {"section_type": s["section_type"], "content": s["content"]}
        for s in sections
    ]
    return ref_sections, citations


def generate(dry_run: bool = False) -> None:
    pairs   = json.loads(QA_PAIRS_PATH.read_text())
    updated = []

    with httpx.Client(base_url=ARIA_BASE_URL, timeout=30) as client:
        for pair in pairs:
            print(f"\nQuery [{pair['id']}]: {pair['query'][:70]}...")

            if dry_run:
                print("  [dry-run] skipping ARIA call")
                updated.append(pair)
                continue

            run_id = _submit_query(client, pair["query"])
            print(f"  Submitted run_id={run_id}")
            result = _poll_until_done(client, run_id)

            ref_sections, ref_citations = _report_to_reference(result)
            pair["reference_sections"]  = ref_sections
            pair["reference_citations"] = ref_citations
            pair["min_section_count"]   = max(3, len(ref_sections))
            updated.append(pair)
            print(f"  Captured {len(ref_sections)} sections, {len(ref_citations)} citations.")

    QA_PAIRS_PATH.write_text(json.dumps(updated, indent=2))
    print(f"\n✓ Dataset written to {QA_PAIRS_PATH}")
    if not dry_run:
        print("  Commit with: git add evals/datasets/qa_pairs.json && git commit -m 'chore: regenerate eval dataset'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate ARIA eval dataset")
    parser.add_argument("--dry-run", action="store_true", help="Skip ARIA calls, validate structure only")
    args = parser.parse_args()
    generate(dry_run=args.dry_run)
