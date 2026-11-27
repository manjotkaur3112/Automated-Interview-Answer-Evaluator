# Interview Answer Evaluator (CSB306 NLP-03, advanced build)

A Flask app that grades a written answer to a technical interview question with an ensemble
of NLP models and shows the evidence behind every score.

## Run

```bash
python -m venv venv
venv\Scripts\activate                     # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm   # optional, better sentence splitting
python app.py                             # http://127.0.0.1:5000
```

The first run downloads three small models from Hugging Face (about 500 MB in total, internet
needed once). Any model that fails to load is skipped and the app keeps running; the chips at
the top of the page show what is active.

Optional Claude judge: `set ANTHROPIC_API_KEY=...` (macOS/Linux: `export`) before `python app.py`.

## Pipeline

| Stage | Technique | Model |
|---|---|---|
| Relevance | Bi-encoder cosine similarity, blended 50/50 with a cross-encoder | `all-MiniLM-L6-v2`, `cross-encoder/stsb-roberta-base` |
| Completeness | The reference is split into atomic key points. Each is matched against the answer's sentences (alignment), then verified by lexical hit or NLI entailment | `cross-encoder/nli-deberta-v3-small` |
| Correctness | NLI contradiction detection. An answer that says the opposite of a key point is flagged, and the overall score is capped at 70 | same NLI model |
| Terminology | Expected technical terms (curated, or spaCy noun chunks for custom questions) | spaCy |
| Clarity | Length fit, sentence length, fillers, repetition, connectors, reading grade | rules, textstat |
| LLM judge (optional) | Rubric grading, model answer and follow-up question; blended with the local score (`LLM_WEIGHT`, default 0.35). The answer is wrapped in tags with an injection guard | Claude via `anthropic` |

Weights: relevance 25, completeness 30, correctness 20, terminology 10, clarity 15. If a model
is missing, its dimension is dropped and the rest are renormalised. Without NLI, factual
correctness is not checked (the UI hides that bar).

## New in this version

| Feature | What it does |
|---|---|
| **Mock interview** | A timed round of 3-10 questions, ordered easy to hard and weighted toward weak topics and reviews that are due. You see one report at the end: readiness label, topic and skill breakdown, the points you missed most often, a study plan, and a print/PDF button |
| **Spaced repetition** | Every bank question gets an SM-2 style review date from your score. `Suggest next` serves due reviews first and a badge shows how many are due |
| **Confidence band** | Each score comes with a +/- band driven by model disagreement, borderline key points, very short answers, missing models and disagreement with the Claude judge |
| **Follow-up questions** | Works offline: the weakest key point becomes an interviewer-style follow-up you can answer and get graded on straight away |
| **Answer timing** | Seconds per answer are stored and shown in reports |
| **CSV export** | `/api/export.csv` (formula-injection safe) |
| **Ablation benchmark** | `python scripts/benchmark.py --ablation` compares TF-IDF, SBERT, +cross-encoder, +NLI, with bootstrap 95% intervals |
| **Docker + CI** | `Dockerfile` (gunicorn) and a GitHub Actions workflow that runs the tests without downloading models |

Other features: reranking against all other questions (warns if you picked the wrong one),
evidence sentence for each key point, sentences that matched nothing, keyword-stuffing alert,
SQLite attempt history, per-topic and per-dimension analytics, adaptive "Suggest next"
(weakest topic first), voice answers (browser speech recognition, Chrome or Edge), custom
questions with auto-extracted key points, request rate limiting, light and dark theme.

## Settings (environment variables)

`FORCE_TFIDF=1` offline mode. `LIGHT_MODE=1` embeddings only (skip cross-encoder and NLI).
`SBERT_MODEL`, `CROSS_ENCODER_MODEL`, `NLI_MODEL` swap models (for example
`BAAI/bge-base-en-v1.5`). `ANTHROPIC_MODEL`, `LLM_WEIGHT`, `DISABLE_LLM=1`, `DB_PATH`, `PORT`.

## Layout

```
app.py                 app factory and API (evaluate, history, analytics, next, sessions, review, export)
db.py                  SQLite persistence, spaced-repetition state, sessions (auto-migrates old databases)
engine/srs.py          SM-2 style review scheduling
engine/planner.py      mock-interview planning and the session report
engine/followup.py     offline follow-up question generator
engine/backends.py     SBERT, TF-IDF fallback, cross-encoder, NLI, ModelHub
engine/keypoints.py    question loading, key-point and term extraction (spaCy)
engine/scorer.py       ensemble scoring, evidence, alerts, feedback
engine/clarity.py      clarity metrics
engine/llm.py          optional Claude judge
data/questions.json    14 questions with reference answers and key points
data/labeled_answers.csv   tiny seed set for the benchmark (replace with real labels)
scripts/benchmark.py   Pearson / Spearman / MAE against human scores
tests/                 python -m unittest discover -s tests -v
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/evaluate` | score one answer (`question_id` or `custom`, optional `seconds`) |
| `POST /api/session/start` | `{count, category}` -> session id and first question |
| `POST /api/session/<id>/answer` | score the current question, return the next one |
| `GET /api/session/<id>/report` | aggregated report and study plan |
| `GET /api/review/due` | questions whose spaced-repetition date has arrived |
| `GET /api/next`, `/api/history`, `/api/analytics`, `/api/export.csv` | practice helpers and data export |

## Docker

```bash
docker build -t iae-pro . && docker run -p 5000:5000 -v iae-models:/models iae-pro
```

## Evaluating your system (for the report)

Collect 40-60 real answers, have two people score them 0-100, save them in
`data/labeled_answers.csv`, then run `python scripts/benchmark.py`. Run `python scripts/benchmark.py --ablation` to compare
configurations (TF-IDF only, SBERT, SBERT + cross-encoder, + NLI) with bootstrap 95% intervals.
The seed file was written by the author, so its numbers are only a format demo.
