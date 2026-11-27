"""Offline follow-up question generator.

Works without an LLM: it turns the weakest key point of an answer into a probing question
and supplies a mini reference so the follow-up can be graded by the normal pipeline.
"""
from __future__ import annotations

import re

_PRIORITY = {"contradicted": 0, "missing": 1, "partial": 2}


def _question_for(name: str, text: str) -> str:
    low = name.lower()
    if " vs " in low or "versus" in low or "difference" in low:
        return f"Can you walk me through the difference in: {name}?"
    if re.search(r"\b(when|use|choose|trade)", low):
        return f"How would you decide in practice? Specifically: {name}."
    return f"Can you explain this part in more detail: {name}?"


def build_followup(keypoint_rows: list[dict], category: str = "") -> dict | None:
    """Pick the weakest key point and return {question, reference, focus, status} or None."""
    gaps = [r for r in keypoint_rows if r["status"] in _PRIORITY]
    if not gaps:
        return None
    gaps.sort(key=lambda r: (_PRIORITY[r["status"]], r.get("sim", 0)))
    top = gaps[0]
    return {"question": _question_for(top["name"], top["text"]), "reference": top["text"] + ".",
            "focus": top["name"], "status": top["status"]}
