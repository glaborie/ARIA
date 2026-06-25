"""
guardrails/pii.py
Presidio-based PII masking before any LLM call, with reversible substitution
so the final report can be de-masked for the original requester.

Usage:
    masked_text, vault = mask_pii(text)
    ...  # LLM calls only ever see masked_text
    final_text = unmask_pii(llm_output, vault)
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from presidio_analyzer import AnalyzerEngine

logger = logging.getLogger(__name__)

_ENTITIES = [
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "IBAN_CODE",
    "PERSON",
    "CREDIT_CARD",
    "US_SSN",
    "LOCATION",
]

_analyzer = AnalyzerEngine()


@dataclass
class PIIVault:
    """Reversible substitution map: placeholder -> original value."""
    mapping: dict[str, str] = field(default_factory=dict)

    def add(self, placeholder: str, original: str) -> None:
        self.mapping[placeholder] = original

    def is_empty(self) -> bool:
        return not self.mapping


def mask_pii(text: str, *, entities: list[str] | None = None) -> tuple[str, PIIVault]:
    """
    Detect and replace PII with stable placeholders like <EMAIL_ADDRESS_1>.
    Returns the masked text and a vault to reverse the substitution later.
    """
    vault = PIIVault()
    if not text:
        return text, vault

    results = _analyzer.analyze(text=text, entities=entities or _ENTITIES, language="en")
    if not results:
        return text, vault

    # Replace right-to-left so earlier offsets stay valid; counters give each
    # entity type unique, reversible placeholders (<EMAIL_ADDRESS_1>, _2, ...)
    counters: dict[str, int] = {}
    masked_text = text
    for r in sorted(results, key=lambda r: r.start, reverse=True):
        counters[r.entity_type] = counters.get(r.entity_type, 0) + 1
        placeholder = f"<{r.entity_type}_{counters[r.entity_type]}>"
        original = text[r.start:r.end]
        vault.add(placeholder, original)
        masked_text = masked_text[: r.start] + placeholder + masked_text[r.end :]

    logger.info("Masked %d PII entities (%s)", len(results), sorted({r.entity_type for r in results}))
    return masked_text, vault


def unmask_pii(text: str, vault: PIIVault) -> str:
    """Reverse mask_pii substitutions in LLM output / final report text."""
    if vault.is_empty():
        return text
    result = text
    for placeholder, original in vault.mapping.items():
        result = result.replace(placeholder, original)
    return result
