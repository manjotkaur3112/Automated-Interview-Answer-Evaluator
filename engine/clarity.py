"""Clarity dimension: length fit, sentence length, filler words, repetition, connectors."""
from __future__ import annotations

from .text import clamp, stem_tokens, tokenize

FILLERS = ["um", "uh", "basically", "actually", "you know", "kind of", "sort of", "stuff",
           "things", "etc", "i guess", "literally", "maybe", "probably", "i think"]
CONNECTORS = ["because", "therefore", "which", "while", "whereas", "however", "for example",
              "such as", "for instance", "as a result", "hence", "thus", "unlike", "first",
              "also", "but", "since", "so that", "in contrast", "on the other hand"]


def score_clarity(answer: str, reference: str, sentences: list[str]) -> dict:
    words = tokenize(answer)
    n = len(words)
    ref_n = max(1, len(tokenize(reference)))
    sentences = sentences or [answer]
    avg_len = n / max(1, len(sentences))
    lowered = " " + " ".join(words) + " "

    lo, hi = 0.45 * ref_n, 1.8 * ref_n
    if n < lo:
        length = n / lo
    elif n > hi:
        length = max(0.6, 1 - (n - hi) / hi * 0.5)
    else:
        length = 1.0

    if avg_len < 8:
        sent = max(0.5, avg_len / 8)
    elif avg_len > 28:
        sent = max(0.4, 1 - (avg_len - 28) / 30)
    else:
        sent = 1.0

    found_fillers = [f for f in FILLERS if f" {f} " in lowered]
    filler_count = sum(lowered.count(f" {f} ") for f in found_fillers)
    filler = clamp(1 - (filler_count / max(1, n)) * 8)

    content = stem_tokens(answer)
    ttr = len(set(content)) / len(content) if len(content) >= 8 else 1.0
    repetition = clamp((ttr - 0.35) / 0.35)

    found_conn = [c for c in CONNECTORS if f" {c} " in lowered]
    structure = min(1.0, len(found_conn) / 3)

    score = 0.30 * length + 0.25 * sent + 0.20 * filler + 0.10 * repetition + 0.15 * structure
    metrics = {"words": n, "sentences": len(sentences), "avg_sentence_words": round(avg_len, 1),
               "target_words": f"{round(lo)}-{round(hi)}", "fillers": found_fillers,
               "connectors": found_conn}
    try:  # optional readability grade
        import textstat
        metrics["reading_grade"] = round(textstat.flesch_kincaid_grade(answer), 1)
    except Exception:
        pass
    return {"score": round(score * 100), "metrics": metrics,
            "parts": {"length": round(length * 100), "sentences": round(sent * 100),
                      "fillers": round(filler * 100), "repetition": round(repetition * 100),
                      "structure": round(structure * 100)}}
