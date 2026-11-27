"""Question loading, key-point extraction and salient-term extraction."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .text import STOPWORDS, contains_phrase, regex_sentences, shorten, stem_tokens, tokenize


@dataclass
class KeyPoint:
    name: str
    text: str
    keywords: list[str]


def load_questions(path: str | Path | None = None) -> list[dict]:
    path = Path(path) if path else Path(__file__).resolve().parent.parent / "data" / "questions.json"
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=1)
def get_nlp():
    """spaCy pipeline if available (better sentence splitting and noun chunks)."""
    try:
        import spacy

        return spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    except Exception:
        return None


def split_sentences(text: str, min_words: int = 2) -> list[str]:
    nlp = get_nlp()
    if nlp is not None:
        sents = [s.text.strip() for s in nlp(text).sents]
    else:
        sents = regex_sentences(text)
    return [s for s in sents if len(s.split()) >= min_words]


def auto_keypoints(reference: str) -> list[KeyPoint]:
    """Split a reference answer into atomic claims (sentences, then ';' clauses)."""
    claims: list[str] = []
    for sent in split_sentences(reference, min_words=3):
        claims.extend(c.strip() for c in re.split(r";\s+", sent) if len(c.split()) >= 3)
    return [KeyPoint(name=shorten(c, 60), text=c, keywords=[]) for c in claims]


def keypoints_for(question: dict) -> list[KeyPoint]:
    concepts = question.get("concepts") or []
    if concepts:
        return [KeyPoint(c["name"], c.get("description") or c["name"], list(c.get("keywords", [])))
                for c in concepts]
    return auto_keypoints(question["reference"])


def salient_terms(question: dict, limit: int = 12) -> list[str]:
    """Technical terms an ideal answer is expected to use."""
    if question.get("terms"):
        return list(question["terms"])[:limit]
    ref = question["reference"]
    terms: list[str] = []
    ref_stems = stem_tokens(ref)
    # curated keywords that really occur in the reference answer
    for c in question.get("concepts") or []:
        for kw in c.get("keywords", []):
            if contains_phrase(ref_stems, kw) and kw not in terms:
                terms.append(kw)
    if not terms:
        nlp = get_nlp()
        if nlp is not None:
            for chunk in nlp(ref).noun_chunks:
                words = [t.text.lower() for t in chunk if not t.is_stop and t.is_alpha]
                if words and len(" ".join(words)) > 3:
                    terms.append(" ".join(words))
        else:  # heuristic: long, rare-looking words
            terms = [t for t in dict.fromkeys(tokenize(ref)) if len(t) >= 7 and t not in STOPWORDS]
    return list(dict.fromkeys(terms))[:limit]
