"""Mock-interview planning and the end-of-session report. Pure functions (easy to test)."""
from __future__ import annotations

import random
from collections import Counter, defaultdict

DIFF_RANK = {"Easy": 0, "Medium": 1, "Hard": 2}


def plan_session(public: list[dict], seen: dict[str, int], due_ids: list[str], weak_cats: list[str],
                 n: int = 5, category: str | None = None, rng: random.Random | None = None) -> list[str]:
    """Pick n question ids: due reviews first, then unseen questions from weak topics, then fill.

    The final order warms up from easy to hard, like a real interview.
    """
    rng = rng or random.Random()
    pool = [q for q in public if not category or q["category"] == category]
    by_id = {q["id"]: q for q in pool}
    chosen: list[str] = []

    for qid in due_ids:  # at most half the session is review so new material still appears
        if qid in by_id and len(chosen) < max(1, n // 2):
            chosen.append(qid)

    order = [c for c in weak_cats if not category or c == category]
    order += [c for c in dict.fromkeys(q["category"] for q in pool) if c not in order]
    queues = {c: [q["id"] for q in pool if q["category"] == c and q["id"] not in seen and q["id"] not in chosen]
              for c in order}
    for qs in queues.values():
        rng.shuffle(qs)
    while len(chosen) < n and any(queues.values()):  # round-robin, weakest topic first
        for c in order:
            if queues[c] and len(chosen) < n:
                chosen.append(queues[c].pop())

    rest = [q["id"] for q in pool if q["id"] not in chosen]
    rng.shuffle(rest)
    chosen += rest[: max(0, n - len(chosen))]
    return sorted(chosen, key=lambda i: DIFF_RANK.get(by_id[i].get("difficulty"), 1))


def readiness(avg: float) -> tuple[str, str]:
    if avg >= 85:
        return "Interview-ready", "You would likely pass this round. Keep answers under a minute when spoken."
    if avg >= 70:
        return "Almost there", "Solid base. Close the gaps listed below and retry the weakest questions."
    if avg >= 50:
        return "Needs practice", "You know parts of each topic. Study the missed points, then redo this session."
    return "Not ready yet", "Start from the reference answers, then retry in your own words."


def build_report(attempts: list[dict], questions: dict[str, dict]) -> dict:
    """Aggregate a finished session into scores, topic breakdown, recurring gaps and a study plan."""
    if not attempts:
        return {"count": 0}
    avg = sum(a["overall"] for a in attempts) / len(attempts)
    label, advice = readiness(avg)

    cats: dict[str, list[int]] = defaultdict(list)
    for a in attempts:
        cats[a["category"]].append(a["overall"])
    topics = sorted(({"category": c, "average": round(sum(v) / len(v)), "attempts": len(v)}
                     for c, v in cats.items()), key=lambda t: t["average"])

    dims = {}
    for k in ("relevance", "completeness", "correctness", "terminology", "clarity"):
        vals = [a[k] for a in attempts if a.get(k) is not None]
        if vals:
            dims[k] = round(sum(vals) / len(vals))

    gap_counter: Counter = Counter()
    gap_source: dict[str, str] = {}
    for a in attempts:
        for g in a["gaps"]:
            gap_counter[g] += 1
            gap_source.setdefault(g, a["question"])
    gaps = [{"point": g, "times": n, "question": gap_source[g]} for g, n in gap_counter.most_common(6)]

    plan = []
    if topics and topics[0]["average"] < 85:
        plan.append(f"Focus topic: {topics[0]['category']} (average {topics[0]['average']}).")
    weakest_dim = min(dims, key=dims.get) if dims else None
    tips = {"relevance": "Open each answer with a one-sentence definition before adding detail.",
            "completeness": "Before answering, list the 3-4 points an ideal answer must cover.",
            "correctness": "Re-read the reference answers for facts you got wrong; accuracy matters most.",
            "terminology": "Use the exact technical terms an interviewer expects, and define them briefly.",
            "clarity": "Shorten sentences and link ideas with because, therefore and for example."}
    if weakest_dim and dims[weakest_dim] < 80:
        plan.append(f"Weakest skill: {weakest_dim} ({dims[weakest_dim]}). {tips[weakest_dim]}")
    for g in gaps[:3]:
        plan.append(f"Revise: {g['point']} (missed {g['times']}x, from \"{g['question']}\").")
    lows = [a for a in attempts if a["overall"] < 60]
    if lows:
        plan.append(f"Retry {len(lows)} question(s) scoring below 60; they are scheduled for review soon.")

    secs = [a["seconds"] for a in attempts if a.get("seconds")]
    return {
        "count": len(attempts), "average": round(avg), "label": label, "advice": advice,
        "best": max(a["overall"] for a in attempts), "worst": min(a["overall"] for a in attempts),
        "topics": topics, "dimensions": dims, "gaps": gaps, "plan": plan,
        "avg_seconds": round(sum(secs) / len(secs)) if secs else None,
        "items": [{"question": a["question"], "category": a["category"], "overall": a["overall"],
                   "band": a.get("band"), "seconds": a.get("seconds")} for a in attempts],
    }
