"""Small text helpers shared by the engine modules."""
from __future__ import annotations

import re

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with", "is", "are",
    "was", "were", "be", "been", "it", "its", "this", "that", "these", "those", "as",
    "at", "by", "from", "so", "do", "does", "can", "will", "would", "should", "than",
    "then", "there", "their", "they", "them", "we", "you", "i", "s", "has", "have", "had",
}


def stem(word: str) -> str:
    """Tiny suffix stripper, good enough for matching technical vocabulary."""
    if len(word) <= 3 or word.endswith("ss"):
        return word
    for suf in ("ization", "ations", "ation", "ments", "ment", "ings", "ing",
                "edly", "ed", "ies", "es", "ly", "s"):
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            base = word[: -len(suf)]
            if suf == "ies":
                base += "y"
            return base.rstrip("e") if len(base) > 3 else base
    return word.rstrip("e") if len(word) > 4 else word


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+[+#]*", text.lower())


def stem_tokens(text: str, drop_stop: bool = True) -> list[str]:
    toks = tokenize(text)
    if drop_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    return [stem(t) for t in toks]


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def contains_phrase(stemmed: list[str], phrase: str) -> bool:
    """True if the stemmed phrase (1+ words) appears contiguously in a stemmed token list."""
    kw = [stem(t) for t in tokenize(phrase)]
    if not kw:
        return False
    n = len(kw)
    return any(stemmed[i:i + n] == kw for i in range(len(stemmed) - n + 1))


def regex_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def shorten(text: str, limit: int = 150) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"
