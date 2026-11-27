"""Compare the scorer with human scores: Pearson, Spearman, MAE and bootstrap 95% intervals.

Usage:
  python scripts/benchmark.py [labeled.csv]              score with the full configured hub
  python scripts/benchmark.py [labeled.csv] --ablation   compare TF-IDF / SBERT / +cross / +NLI

CSV columns: question_id, human_score (0-100), answer.

NOTE: data/labeled_answers.csv is a tiny SEED set written by the project author to show the
format. For your report, collect real answers (classmates, friends) and have two people
score them, then replace the file and report these numbers.
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engine import AnswerScorer, ModelHub, load_questions  # noqa: E402
from engine.backends import TfidfEmbedder  # noqa: E402

DEFAULT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "labeled_answers.csv")


def ranks(a):
    order = np.argsort(a)
    r = np.empty(len(a))
    r[order] = np.arange(len(a))
    for v in set(a):  # average ranks for ties
        idx = [i for i, x in enumerate(a) if x == v]
        r[idx] = np.mean(r[idx])
    return r


def pearson(h, s):
    return float(np.corrcoef(h, s)[0, 1]) if np.std(h) and np.std(s) else float("nan")


def spearman(h, s):
    return pearson(ranks(list(h)), ranks(list(s)))


def bootstrap_ci(h, s, fn, n=1000, seed=0):
    """95% percentile interval, resampling (human, system) pairs with replacement."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(h), len(h))
        v = fn(h[idx], s[idx])
        if not np.isnan(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float("nan"),) * 2


def read_rows(path):
    with open(path, encoding="utf-8") as fh:
        return [(r["question_id"], float(r["human_score"]), r["answer"]) for r in csv.DictReader(fh)]


def run(hub, questions, rows):
    scorer = AnswerScorer(hub, questions, judge=None)
    return np.array([scorer.evaluate(a, scorer.bank[qid])["overall"] for qid, _, a in rows], dtype=float)


def corpus_of(questions):
    return [q["reference"] for q in questions] + [c["description"] for q in questions for c in q["concepts"]]


def configurations(questions):
    """Yield (name, hub). Neural variants appear only when their models can be loaded."""
    yield "TF-IDF only", ModelHub(TfidfEmbedder(corpus_of(questions)))
    full = ModelHub.load(corpus_of(questions))
    if full.embedder.name.startswith("SBERT"):
        yield "SBERT", ModelHub(full.embedder)
        if full.cross:
            yield "SBERT + cross-encoder", ModelHub(full.embedder, cross=full.cross)
        if full.nli:
            yield "SBERT + NLI", ModelHub(full.embedder, nli=full.nli)
        if full.cross and full.nli:
            yield "Full ensemble", full
    else:
        print("(neural models unavailable here, so only the TF-IDF row can be produced)")


def report(name, h, s, ci=True):
    p, sp, mae = pearson(h, s), spearman(h, s), float(np.mean(np.abs(h - s)))
    extra = ""
    if ci and len(h) >= 8:
        lo, hi = bootstrap_ci(h, s, pearson)
        extra = f"  [95% CI {lo:.2f}, {hi:.2f}]"
    print(f"{name:<24} r={p:6.3f}  rho={sp:6.3f}  MAE={mae:5.1f}{extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=DEFAULT_CSV)
    ap.add_argument("--ablation", action="store_true", help="compare model configurations")
    args = ap.parse_args()
    questions, rows = load_questions(), read_rows(args.csv)
    h = np.array([r[1] for r in rows])
    print(f"n = {len(h)} labelled answers" + ("  (small sample: intervals are wide)" if len(h) < 40 else ""))
    if args.ablation:
        for name, hub in configurations(questions):
            report(name, h, run(hub, questions, rows))
        return
    hub = ModelHub.load(corpus_of(questions))
    d = hub.describe()
    print(f"Backend: {d['embedder']}  | NLI: {d['nli']}")
    report("Configured hub", h, run(hub, questions, rows))


if __name__ == "__main__":
    main()
