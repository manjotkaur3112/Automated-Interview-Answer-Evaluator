"""Spaced repetition (SM-2 style) scheduling for question reviews.

Each attempt maps the 0-100 score to a 0-5 quality value. Quality below 3 resets the
interval; otherwise the interval grows by the ease factor. Pure functions, no I/O.
"""
from __future__ import annotations

from datetime import date, timedelta

MIN_EASE = 1.3


def quality_from_score(score: int) -> int:
    return 5 if score >= 90 else 4 if score >= 78 else 3 if score >= 65 else 2 if score >= 50 else 1 if score >= 30 else 0


def next_state(ease: float, interval: int, reps: int, score: int, today: date | None = None) -> dict:
    """Return the new (ease, interval_days, reps, due) after one attempt."""
    today = today or date.today()
    q = quality_from_score(score)
    if q < 3:
        reps, interval = 0, 1
    else:
        reps += 1
        interval = 1 if reps == 1 else 3 if reps == 2 else max(1, round(interval * ease))
    ease = max(MIN_EASE, ease + 0.1 - (5 - q) * (0.08 + (5 - q) * 0.02))
    return {"ease": round(ease, 3), "interval": interval, "reps": reps,
            "due": (today + timedelta(days=interval)).isoformat()}
