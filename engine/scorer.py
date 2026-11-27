"""Ensemble answer scorer.

Dimensions (0-100) and base weights:
  relevance    25%  bi-encoder similarity, blended with a cross-encoder when available
  completeness 30%  per key point: lexical hit, NLI entailment or embedding alignment
  correctness  20%  NLI contradiction check against the key points (needs an NLI model)
  terminology  10%  expected technical terms used
  clarity      15%  length fit, sentence length, filler words, repetition, connectors
Weights are renormalised over the dimensions that are available, so the offline fallback
still produces a sensible score. A confident contradiction caps the overall score.
"""
from __future__ import annotations

import numpy as np

from .backends import ModelHub
from .clarity import score_clarity
from .followup import build_followup
from .keypoints import KeyPoint, keypoints_for, salient_terms, split_sentences
from .text import clamp, contains_phrase, shorten, stem_tokens

BASE_WEIGHTS = {"relevance": 0.25, "completeness": 0.30, "correctness": 0.20,
                "terminology": 0.10, "clarity": 0.15}
LABELS = {"relevance": "Semantic relevance", "completeness": "Completeness",
          "correctness": "Factual correctness", "terminology": "Technical terminology",
          "clarity": "Clarity"}
STATUS_POINTS = {"covered": 1.0, "paraphrased": 0.85, "partial": 0.5, "missing": 0.0,
                 "contradicted": 0.0}
CONTRADICTION_CAP = 70


class AnswerScorer:
    def __init__(self, hub: ModelHub, questions: list[dict], judge=None, llm_weight: float = 0.35):
        self.hub = hub
        self.bank = {q["id"]: q for q in questions}
        self.judge = judge
        self.llm_weight = llm_weight

    def public_questions(self) -> list[dict]:
        return [{k: q[k] for k in ("id", "category", "difficulty", "question")}
                for q in self.bank.values()]

    # ------------------------------------------------------------------ main entry
    def evaluate(self, answer: str, question: dict, custom: bool = False) -> dict:
        answer = answer.strip()
        ref = question["reference"]
        sentences = split_sentences(answer) or [answer]
        kps = keypoints_for(question)

        relevance = self._relevance(answer, ref)
        keypoint_rows, unsupported = self._assess_keypoints(answer, sentences, kps)
        completeness = self._completeness(keypoint_rows)
        correctness = self._correctness(keypoint_rows)
        terminology = self._terminology(answer, question)
        clarity = score_clarity(answer, ref, sentences)
        cm = clarity["metrics"]
        clarity["note"] = f"{cm['words']} words (target {cm['target_words']}), {cm['sentences']} sentences"

        dims = {"relevance": relevance, "completeness": completeness, "correctness": correctness,
                "terminology": terminology, "clarity": clarity}
        active = {k: v for k, v in dims.items() if v is not None}
        total_w = sum(BASE_WEIGHTS[k] for k in active)
        weights = {k: BASE_WEIGHTS[k] / total_w for k in active}
        local = sum(weights[k] * active[k]["score"] for k in active)

        alerts = self._alerts(keypoint_rows, relevance, terminology, answer)
        if any(r["status"] == "contradicted" for r in keypoint_rows):
            local = min(local, CONTRADICTION_CAP)
        local = round(local)

        judge = self._judge(question, kps, answer)
        overall = local
        if judge and "overall" in judge:
            overall = round((1 - self.llm_weight) * local + self.llm_weight * judge["overall"])

        result = {
            "overall": overall,
            "local_overall": local,
            "grade": self._grade(overall),
            "dimensions": [{"key": k, "label": LABELS[k], "score": active[k]["score"],
                            "weight": round(weights[k], 3), "note": active[k]["note"]}
                           for k in BASE_WEIGHTS if k in active],
            "keypoints": keypoint_rows,
            "unsupported": unsupported,
            "alerts": alerts,
            "clarity": {"metrics": clarity["metrics"], "parts": clarity["parts"]},
            "judge": judge,
            "models": self.hub.describe(),
            "reference": ref,
            "question": question["question"],
            "category": question.get("category", "Custom"),
            "off_topic": None if custom else self._off_topic(answer, question["id"]),
            "confidence": self._confidence(active, keypoint_rows, answer, bool(judge and "overall" in judge), local,
                                           judge["overall"] if judge and "overall" in judge else None),
            "followup": build_followup(keypoint_rows, question.get("category", "")),
        }
        result["feedback"] = self._feedback(result, dims)
        return result

    # ------------------------------------------------------------------ dimensions
    def _relevance(self, answer: str, ref: str) -> dict:
        emb = self.hub.embedder
        raw = emb.sim(answer, [ref])[0]
        bi = emb.calibrate(raw)
        score, note = bi, f"Embedding similarity to the reference: {raw:.2f}"
        if self.hub.cross:
            ce = self.hub.cross.score(answer, ref)
            score = 0.5 * bi + 0.5 * ce
            note += f"; cross-encoder {ce:.2f}"
        return {"score": round(score * 100), "note": note}

    def _premise(self, answer: str, sentences: list[str], sims: np.ndarray) -> str:
        if len(answer.split()) <= 150:
            return answer
        best = np.argsort(-sims.max(axis=0))[:4]
        return " ".join(sentences[i] for i in sorted(best))

    def _assess_keypoints(self, answer, sentences, kps: list[KeyPoint]):
        emb = self.hub.embedder
        sims = emb.sim_matrix([k.text for k in kps], sentences)  # (key points, sentences)
        best_idx, best_sim = sims.argmax(axis=1), sims.max(axis=1)
        stemmed = stem_tokens(answer)

        nli_probs = None
        if self.hub.nli:
            premise = self._premise(answer, sentences, sims)
            nli_probs = self.hub.nli.probs([(premise, k.text) for k in kps])

        rows = []
        for i, kp in enumerate(kps):
            lex = next((kw for kw in kp.keywords if contains_phrase(stemmed, kw)), None)
            sim = float(best_sim[i])
            pe = pc = None
            if nli_probs:
                pe, pc = nli_probs[i]["entail"], nli_probs[i]["contra"]
            status, via = self._decide(lex, sim, pe, pc, emb)
            rows.append({
                "name": kp.name, "text": kp.text, "status": status, "via": via,
                "evidence": shorten(sentences[best_idx[i]]) if status != "missing" else None,
                "sim": round(sim, 2),
                "entail": None if pe is None else round(pe, 2),
                "contra": None if pc is None else round(pc, 2),
            })

        unsupported = []
        if len(sentences) >= 3:
            floor = emb.partial_sim * 0.6
            col_best = sims.max(axis=0)
            unsupported = [shorten(sentences[j]) for j in range(len(sentences)) if col_best[j] < floor][:3]
        return rows, unsupported

    @staticmethod
    def _decide(lex, sim, pe, pc, emb) -> tuple[str, str]:
        if pe is not None:  # NLI available
            if pc >= 0.6 and pe < 0.35:
                return "contradicted", f"The answer seems to conflict with this ({pc:.0%} contradiction)"
            if pe >= 0.55:
                return "covered", f"Entailed by your answer ({pe:.0%})"
            if lex and pc < 0.5:
                return "covered", f'Mentions "{lex}"'
            if (sim >= emb.covered_sim and pc < 0.5) or pe >= 0.35:
                return "paraphrased", "Explained in different words"
            if sim >= emb.partial_sim or pe >= 0.2 or lex:
                return "partial", "Touched on, but not stated clearly"
            return "missing", "Not found in your answer"
        if lex:
            return "covered", f'Mentions "{lex}"'
        if sim >= emb.covered_sim:
            return "paraphrased", "Explained in different words"
        if sim >= emb.partial_sim:
            return "partial", "Touched on, but not stated clearly"
        return "missing", "Not found in your answer"

    @staticmethod
    def _completeness(rows) -> dict:
        pts = sum(STATUS_POINTS[r["status"]] for r in rows)
        found = sum(r["status"] in ("covered", "paraphrased") for r in rows)
        return {"score": round(pts / max(1, len(rows)) * 100),
                "note": f"{found} of {len(rows)} key points stated clearly"}

    @staticmethod
    def _correctness(rows) -> dict | None:
        if rows and rows[0]["contra"] is None:
            return None  # no NLI model, cannot judge correctness
        bad = sum(r["status"] == "contradicted" for r in rows)
        score = 100 - 100 * min(1.0, 1.5 * bad / max(1, len(rows)))
        return {"score": round(score),
                "note": "No contradictions found" if not bad else f"{bad} statement(s) conflict with the reference"}

    @staticmethod
    def _terminology(answer: str, question: dict) -> dict | None:
        terms = salient_terms(question)
        if not terms:
            return None
        stemmed = stem_tokens(answer)
        found = [t for t in terms if contains_phrase(stemmed, t)]
        need = max(1, round(0.6 * len(terms)))
        return {"score": round(min(1.0, len(found) / need) * 100),
                "note": f"Used {len(found)} of {len(terms)} expected terms", "found": found}

    # ------------------------------------------------------------------ extras
    def _confidence(self, active: dict, rows: list, answer: str, has_judge: bool, local: int,
                    judge_score: int | None) -> dict:
        """How much to trust the score: a +/- band driven by model agreement and answer length.

        Signals: spread between dimension scores, key points left in the grey 'partial' zone,
        very short answers, absent neural models, and disagreement with the LLM judge.
        """
        scores = [v["score"] for v in active.values()]
        spread = float(np.std(scores)) if len(scores) > 1 else 0.0
        grey = sum(r["status"] == "partial" for r in rows) / max(1, len(rows))
        n_words = len(answer.split())
        band = 4 + 0.25 * spread + 12 * grey
        reasons = []
        if n_words < 25:
            band += 6; reasons.append("very short answer")
        if self.hub.nli is None:
            band += 3; reasons.append("no NLI fact-check")
        if not getattr(self.hub, "cross", None):
            band += 2; reasons.append("no cross-encoder")
        if spread > 25:
            reasons.append("dimension scores disagree")
        if grey > 0.3:
            reasons.append("several borderline key points")
        if judge_score is not None:
            gap = abs(judge_score - local)
            if gap > 20:
                band += 0.2 * gap; reasons.append(f"LLM judge differs by {gap} points")
        band = int(round(min(band, 25)))
        level = "high" if band <= 8 else "medium" if band <= 14 else "low"
        return {"band": band, "level": level, "reasons": reasons}

    @staticmethod
    def _alerts(rows, relevance, terminology, answer) -> list[dict]:
        alerts = []
        for r in rows:
            if r["status"] == "contradicted":
                alerts.append({"level": "bad", "text": f"Possible factual error: {r['text']}"})
        if terminology and terminology["score"] >= 80 and relevance["score"] < 35:
            alerts.append({"level": "warn", "text": "Many expected terms but low overall relevance. "
                           "Answers that list keywords without explaining them score poorly."})
        if any(r["status"] == "contradicted" for r in rows):
            alerts.append({"level": "warn", "text": f"Overall score is capped at {CONTRADICTION_CAP} until the error is fixed."})
        return alerts

    def _off_topic(self, answer: str, current_id: str) -> dict | None:
        if current_id not in self.bank:
            return None
        ids = list(self.bank)
        sims = self.hub.embedder.sim(answer, [self.bank[i]["reference"] for i in ids])
        best, cur = int(np.argmax(sims)), ids.index(current_id)
        if ids[best] != current_id and sims[best] > sims[cur] + self.hub.embedder.off_topic_margin:
            return {"question": self.bank[ids[best]]["question"]}
        return None

    def _judge(self, question, kps, answer) -> dict | None:
        if not self.judge:
            return None
        try:
            out = self.judge.grade(question["question"], question["reference"],
                                   [k.text for k in kps], answer)
            out["model"] = getattr(self.judge, "name", "LLM")
            return out
        except Exception as exc:  # network, quota, malformed JSON...
            return {"error": f"LLM judge unavailable ({type(exc).__name__})"}

    # ------------------------------------------------------------------ feedback
    @staticmethod
    def _grade(overall: int) -> str:
        return "Excellent" if overall >= 85 else "Good" if overall >= 70 else "Fair" if overall >= 50 else "Needs work"

    @staticmethod
    def _feedback(r: dict, dims: dict) -> dict:
        strengths, fixes = [], []
        for row in r["keypoints"]:
            if row["status"] == "contradicted":
                fixes.append(f"Correct this: {row['text']} Your answer appears to say otherwise.")
        stated = [k["name"] for k in r["keypoints"] if k["status"] in ("covered", "paraphrased")]
        if stated:
            strengths.append("Clearly stated: " + "; ".join(stated) + ".")
        for row in r["keypoints"]:
            if row["status"] == "missing":
                fixes.append(f"Add: {row['name']}. {row['text']}.")
            elif row["status"] == "partial":
                fixes.append(f"Make this explicit: {row['text']}")
        if dims["relevance"]["score"] >= 75:
            strengths.append("Your answer closely matches the expected explanation.")
        elif dims["relevance"]["score"] < 45:
            fixes.append("Open with a one-sentence definition, then add detail.")
        m, parts = r["clarity"]["metrics"], r["clarity"]["parts"]
        if parts["length"] < 100:
            low = m["words"] < float(m["target_words"].split("-")[0])
            fixes.append(f"Your answer is {'short' if low else 'long'} ({m['words']} words). Aim for about {m['target_words']}.")
        if parts["sentences"] < 80:
            fixes.append(f"Sentences average {m['avg_sentence_words']} words. Aim for 8 to 28.")
        if m["fillers"]:
            fixes.append("Cut filler words: " + ", ".join(m["fillers"]) + ".")
        if parts["structure"] < 60:
            fixes.append("Link ideas with words like because, therefore or for example.")
        if r["clarity"]["metrics"] and dims["clarity"]["score"] >= 80:
            strengths.append("Clear, well-structured wording.")
        if r.get("unsupported"):
            fixes.append("These sentences did not match any expected point; check they are on topic.")
        return {"strengths": strengths, "improvements": fixes}
