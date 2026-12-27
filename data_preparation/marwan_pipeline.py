"""Marwan's application pipeline: Mina -> Heba -> Hamada -> Hend -> JSON."""
from __future__ import annotations

from datetime import date
from typing import Any

from ner_model import predict_request


def process_message(
    text: str,
    domain: str | None = None,
    context: dict[str, Any] | None = None,
    reference_date: str | None = None,
) -> dict[str, Any]:
    """Return a JSON-serializable result from the existing integrated pipeline.

    Domain is supplied by the caller because Heba's current classifier predicts
    Intent only; it does not predict Domain. No duplicate classifier or NER is added.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please provide a non-empty Egyptian Arabic message.")

    effective_date = reference_date or date.today().isoformat()
    result = predict_request(
        text=text.strip(),
        domain=domain or None,
        context=context,
        reference_date=effective_date,
    )

    intent_result = result.get("intent_result", {})
    slot_result = result.get("slot_filling", {})
    return {
        "input_text": text.strip(),
        "normalized_text": result.get("normalized_text", ""),
        "intent": intent_result.get("intent"),
        "intent_scores": intent_result.get("scores", {}),
        "intent_score_type": intent_result.get("score_type"),
        "domain": domain or None,
        "entities": result.get("entities", []),
        "slots": slot_result.get("slots", {}),
        "raw_slots": slot_result.get("raw_slots", {}),
        "missing_fields": slot_result.get("missing_fields", []),
        "unresolved_values": slot_result.get("unresolved_values", []),
        "conflicts": slot_result.get("conflicts", []),
        "follow_up_questions": slot_result.get("follow_up_questions", []),
        "ready": bool(slot_result.get("ready", False)),
        "reference_date": effective_date,
    }
