"""Model backends: bi-encoder (SBERT), cross-encoder, NLI, plus an offline TF-IDF fallback.

Every neural component is optional. ModelHub.load() tries to load each one and records a
note for anything that fails, so the app always starts and reports what is active.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from .text import clamp, stem_tokens


# --------------------------------------------------------------------------- embedders
class _EmbedderBase:
    lo, hi = 0.20, 0.75            # raw cosine range mapped to 0-100 relevance
    covered_sim, partial_sim = 0.62, 0.45
    off_topic_margin = 0.12

    def sim_matrix(self, rows: list[str], cols: list[str]) -> np.ndarray:
        raise NotImplementedError

    def sim(self, a: str, candidates: list[str]) -> list[float]:
        if not candidates:
            return []
        return self.sim_matrix([a], candidates)[0].tolist()

    def calibrate(self, raw: float) -> float:
        return clamp((raw - self.lo) / (self.hi - self.lo))


class SbertEmbedder(_EmbedderBase):
    """Dense bi-encoder similarity with Sentence-Transformers."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # heavy import, keep lazy

        self.name = f"SBERT {model_name}"
        self.model = SentenceTransformer(model_name)
        self._cache: dict[str, np.ndarray] = {}

    def _encode(self, texts: list[str]) -> np.ndarray:
        if len(self._cache) > 5000:
            self._cache.clear()
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            vecs = self.model.encode(missing, normalize_embeddings=True, show_progress_bar=False)
            for text, vec in zip(missing, vecs):
                self._cache[text] = vec
        return np.vstack([self._cache[t] for t in texts])

    def sim_matrix(self, rows, cols):
        return self._encode(rows) @ self._encode(cols).T


class TfidfEmbedder(_EmbedderBase):
    """Offline fallback: TF-IDF cosine over stemmed unigrams and bigrams."""

    lo, hi = 0.05, 0.50
    covered_sim, partial_sim = 0.40, 0.22
    off_topic_margin = 0.10

    def __init__(self, corpus: list[str]):
        self.name = "TF-IDF (offline fallback)"
        self.corpus = corpus

    def sim_matrix(self, rows, cols):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vec = TfidfVectorizer(tokenizer=stem_tokens, lowercase=False, token_pattern=None,
                              ngram_range=(1, 2), sublinear_tf=True)
        matrix = vec.fit_transform(self.corpus + rows + cols)
        n, r = len(self.corpus), len(rows)
        return cosine_similarity(matrix[n:n + r], matrix[n + r:])


# --------------------------------------------------------------------------- cross-encoder
class CrossEncoderSim:
    """Reads (answer, reference) jointly and returns a 0-1 similarity score."""

    def __init__(self, model_name: str = "cross-encoder/stsb-roberta-base"):
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.model = CrossEncoder(model_name)

    def score(self, a: str, b: str) -> float:
        return clamp(float(np.asarray(self.model.predict([(a, b)])).ravel()[0]))


# --------------------------------------------------------------------------- NLI
class NliModel:
    """Natural-language-inference model: does the answer entail or contradict a key point?"""

    DEFAULT_ORDER = ["contradiction", "entailment", "neutral"]

    def __init__(self, model_name: str = "cross-encoder/nli-deberta-v3-small"):
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.model = CrossEncoder(model_name)
        self.order = self.DEFAULT_ORDER
        try:
            id2label = self.model.model.config.id2label
            labels = [str(id2label[i]).lower() for i in range(len(id2label))]
            if set(labels) == set(self.DEFAULT_ORDER):
                self.order = labels
        except Exception:
            pass

    def probs(self, pairs: list[tuple[str, str]]) -> list[dict]:
        """pairs are (premise, hypothesis). Returns entail / neutral / contra probabilities."""
        if not pairs:
            return []
        logits = np.asarray(self.model.predict(pairs), dtype=float)
        if not np.allclose(logits.sum(axis=1), 1.0, atol=1e-3):  # raw logits -> softmax
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            logits = e / e.sum(axis=1, keepdims=True)
        out = []
        for row in logits:
            d = dict(zip(self.order, row))
            out.append({"entail": float(d["entailment"]), "neutral": float(d["neutral"]),
                        "contra": float(d["contradiction"])})
        return out


# --------------------------------------------------------------------------- hub
@dataclass
class ModelHub:
    embedder: _EmbedderBase
    cross: CrossEncoderSim | None = None
    nli: NliModel | None = None
    notes: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, corpus: list[str], force_tfidf: bool | None = None,
             light: bool | None = None) -> "ModelHub":
        if force_tfidf is None:
            force_tfidf = os.getenv("FORCE_TFIDF", "0") == "1"
        if light is None:
            light = os.getenv("LIGHT_MODE", "0") == "1"
        notes: list[str] = []
        embedder: _EmbedderBase | None = None
        cross = nli = None

        if not force_tfidf:
            try:
                embedder = SbertEmbedder(os.getenv("SBERT_MODEL", "all-MiniLM-L6-v2"))
            except Exception as exc:
                notes.append(f"SBERT unavailable ({type(exc).__name__}); using TF-IDF.")
            if embedder is not None and not light:
                try:
                    cross = CrossEncoderSim(os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/stsb-roberta-base"))
                except Exception as exc:
                    notes.append(f"Cross-encoder unavailable ({type(exc).__name__}).")
                try:
                    nli = NliModel(os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-small"))
                except Exception as exc:
                    notes.append(f"NLI model unavailable ({type(exc).__name__}).")
        if embedder is None:
            embedder = TfidfEmbedder(corpus)
        for n in notes:
            print(f"[models] {n}")
        return cls(embedder, cross, nli, notes)

    def describe(self) -> dict:
        return {"embedder": self.embedder.name,
                "cross_encoder": self.cross.name if self.cross else None,
                "nli": self.nli.name if self.nli else None,
                "notes": self.notes}
