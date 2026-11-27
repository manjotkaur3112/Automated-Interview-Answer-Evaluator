"""Flask app: Interview Answer Evaluator (CSB306 NLP-03, advanced build).

Run:  python app.py   then open http://127.0.0.1:5000
"""
from __future__ import annotations

import csv
import io
import os
import random
import time
import uuid
from collections import defaultdict, deque
from datetime import date

from flask import Flask, Response, jsonify, render_template, request

from db import Database
from engine import AnswerScorer, ModelHub, load_questions
from engine.keypoints import auto_keypoints
from engine.llm import ClaudeJudge
from engine.planner import build_report, plan_session
from engine.srs import next_state

MAX_ANSWER_CHARS = 5000
SESSION_MIN, SESSION_MAX = 3, 10
MIN_ANSWER_WORDS = 3
RATE_LIMIT = (30, 60)  # requests per seconds window for /api/evaluate
COOKIE = "iae_cid"


def build_judge():
    if os.getenv("DISABLE_LLM") == "1" or not ClaudeJudge.configured():
        return None
    try:
        return ClaudeJudge()
    except Exception as exc:
        print(f"[llm] Claude judge disabled ({type(exc).__name__})")
        return None


def create_app(scorer: AnswerScorer | None = None, db_path: str | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

    questions = load_questions()
    if scorer is None:
        corpus = [q["reference"] for q in questions] + [c["description"] for q in questions for c in q["concepts"]]
        hub = ModelHub.load(corpus)
        scorer = AnswerScorer(hub, questions, judge=build_judge(),
                              llm_weight=float(os.getenv("LLM_WEIGHT", "0.35")))
    db = Database(db_path or os.getenv("DB_PATH", os.path.join(app.instance_path, "attempts.db")))
    hits: dict[str, deque] = defaultdict(deque)

    def client_id() -> str:
        return request.cookies.get(COOKIE) or request.environ.setdefault("iae.cid", uuid.uuid4().hex)

    @app.after_request
    def set_cookie(resp):
        if not request.cookies.get(COOKIE):
            resp.set_cookie(COOKIE, client_id(), max_age=60 * 60 * 24 * 365, httponly=True, samesite="Lax")
        return resp

    def error(msg: str, status: int = 400):
        return jsonify({"error": msg}), status

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/config")
    def config():
        info = scorer.hub.describe()
        info["llm_judge"] = getattr(scorer.judge, "name", None)
        return jsonify(info)

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "questions": len(scorer.bank), **scorer.hub.describe()})

    @app.get("/api/questions")
    def list_questions():
        return jsonify(scorer.public_questions())

    def throttled(cid: str) -> bool:
        now, window = time.time(), hits[cid]
        while window and now - window[0] > RATE_LIMIT[1]:
            window.popleft()
        if len(window) >= RATE_LIMIT[0]:
            return True
        window.append(now)
        return False

    def check_answer(data: dict):
        """Return (answer, None) or (None, error response)."""
        answer = (data.get("answer") or "").strip()
        if len(answer.split()) < MIN_ANSWER_WORDS:
            return None, error(f"Write at least {MIN_ANSWER_WORDS} words so there is something to evaluate.")
        if len(answer) > MAX_ANSWER_CHARS:
            return None, error(f"Answers are limited to {MAX_ANSWER_CHARS} characters.")
        return answer, None

    def record(cid: str, q: dict, result: dict, answer: str, session_id=None, seconds=None) -> None:
        """Persist the attempt and update the spaced-repetition schedule (bank questions only)."""
        result["attempt_id"] = db.add_attempt(cid, q["id"], result, answer, session_id, seconds)
        if q["id"] in scorer.bank:
            prev = db.get_review(cid, q["id"]) or {"ease": 2.5, "interval": 0, "reps": 0}
            state = next_state(prev["ease"], prev["interval"], prev["reps"], result["overall"])
            db.save_review(cid, q["id"], state, result["overall"])
            result["next_review"] = state["due"]

    @app.post("/api/evaluate")
    def evaluate():
        cid = client_id()
        if throttled(cid):
            return error("Too many requests. Wait a moment and try again.", 429)

        data = request.get_json(silent=True) or {}
        answer, bad = check_answer(data)
        if bad:
            return bad

        custom = data.get("custom")
        if custom:
            qtext = (custom.get("question") or "").strip()
            reference = (custom.get("reference") or "").strip()
            if not qtext or len(reference.split()) < 8:
                return error("Custom mode needs a question and a reference answer of at least 8 words.")
            lines = [c.strip() for c in (custom.get("concepts") or []) if c and c.strip()][:12]
            if lines:
                concepts = [{"name": c, "keywords": [c], "description": c} for c in lines]
            else:  # auto-extract atomic claims from the reference answer
                concepts = [{"name": k.name, "keywords": [], "description": k.text}
                            for k in auto_keypoints(reference)] or [
                    {"name": "Main idea", "keywords": [], "description": reference}]
            q = {"id": "custom", "category": "Custom", "question": qtext,
                 "reference": reference, "concepts": concepts}
            result = scorer.evaluate(answer, q, custom=True)
        else:
            q = scorer.bank.get(data.get("question_id"))
            if q is None:
                return error("Unknown question. Pick one from the list.", 404)
            result = scorer.evaluate(answer, q)

        seconds = data.get("seconds")
        record(cid, q, result, answer, seconds=int(seconds) if isinstance(seconds, (int, float)) and 0 <= seconds < 7200 else None)
        return jsonify(result)

    @app.get("/api/history")
    def history():
        return jsonify(db.history(client_id()))

    @app.delete("/api/history")
    def clear_history():
        db.clear(client_id())
        return jsonify({"ok": True})

    @app.get("/api/analytics")
    def analytics():
        return jsonify(db.analytics(client_id()))

    @app.get("/api/next")
    def next_question():
        """Adaptive practice: pick from the weakest topic, preferring unattempted questions."""
        cid = client_id()
        seen = db.attempted_ids(cid)
        stats = db.analytics(cid)["categories"]
        public = scorer.public_questions()
        due = db.due_reviews(cid, date.today().isoformat())
        for item in due:  # spaced repetition beats everything else
            q = next((x for x in public if x["id"] == item["question_id"]), None)
            if q:
                return jsonify({"question": q, "reason": f"Review due: you scored {item['last_score']} last time."})
        if not seen:
            q = random.choice(public)
            return jsonify({"question": q, "reason": "Here is a random question to get started."})
        weakest = [c["category"] for c in stats if c["category"] != "Custom"]
        for cat in weakest:  # stats are sorted weakest first
            pool = [q for q in public if q["category"] == cat]
            fresh = [q for q in pool if q["id"] not in seen]
            if fresh:
                return jsonify({"question": fresh[0], "reason": f"New question in {cat}, your weakest topic so far."})
            if pool:
                q = min(pool, key=lambda x: seen.get(x["id"], 0))
                return jsonify({"question": q, "reason": f"Retry your lowest-scoring {cat} question."})
        unseen = [q for q in public if q["id"] not in seen] or public
        return jsonify({"question": unseen[0], "reason": "Try a question you have not attempted yet."})

    # ------------------------------------------------------------------ spaced repetition
    @app.get("/api/review/due")
    def review_due():
        public = {q["id"]: q for q in scorer.public_questions()}
        due = [dict(public[d["question_id"]], last_score=d["last_score"], due=d["due"])
               for d in db.due_reviews(client_id(), date.today().isoformat()) if d["question_id"] in public]
        return jsonify({"count": len(due), "questions": due})

    # ------------------------------------------------------------------ mock interview sessions
    def session_payload(sess: dict) -> dict:
        pos, plan = sess["position"], sess["plan"]
        done = pos >= len(plan)
        q = None
        if not done:
            q = next(x for x in scorer.public_questions() if x["id"] == plan[pos])
        return {"session_id": sess["id"], "total": len(plan), "position": pos, "done": done, "question": q}

    @app.post("/api/session/start")
    def session_start():
        cid = client_id()
        data = request.get_json(silent=True) or {}
        try:
            n = int(data.get("count", 5))
        except (TypeError, ValueError):
            return error("count must be a number.")
        n = max(SESSION_MIN, min(SESSION_MAX, n))
        category = data.get("category") or None
        public = scorer.public_questions()
        if category and category not in {q["category"] for q in public}:
            return error("Unknown topic.", 404)
        stats = [c["category"] for c in db.analytics(cid)["categories"] if c["category"] != "Custom"]
        due = [d["question_id"] for d in db.due_reviews(cid, date.today().isoformat())]
        plan = plan_session(public, db.attempted_ids(cid), due, stats, n, category)
        sid = uuid.uuid4().hex[:12]
        db.create_session(cid, sid, plan)
        return jsonify(session_payload(db.get_session(cid, sid)))

    @app.post("/api/session/<sid>/answer")
    def session_answer(sid):
        cid = client_id()
        if throttled(cid):
            return error("Too many requests. Wait a moment and try again.", 429)
        sess = db.get_session(cid, sid)
        if sess is None:
            return error("Session not found.", 404)
        if sess["position"] >= len(sess["plan"]):
            return error("This session is already finished.", 409)
        data = request.get_json(silent=True) or {}
        answer, bad = check_answer(data)
        if bad:
            return bad
        q = scorer.bank[sess["plan"][sess["position"]]]
        result = scorer.evaluate(answer, q)
        seconds = data.get("seconds")
        record(cid, q, result, answer, sid, int(seconds) if isinstance(seconds, (int, float)) and 0 <= seconds < 7200 else None)
        pos = sess["position"] + 1
        db.advance_session(sid, pos, pos >= len(sess["plan"]))
        nxt = session_payload(db.get_session(cid, sid))
        # in a mock interview only a headline is shown per question; the full review comes at the end
        return jsonify({"score": result["overall"], "grade": result["grade"], "attempt_id": result["attempt_id"],
                        "result": result, **nxt})

    @app.get("/api/session/<sid>/report")
    def session_report(sid):
        cid = client_id()
        sess = db.get_session(cid, sid)
        if sess is None:
            return error("Session not found.", 404)
        report = build_report(db.session_attempts(cid, sid), scorer.bank)
        report.update({"session_id": sid, "finished": sess["position"] >= len(sess["plan"]),
                       "planned": len(sess["plan"])})
        return jsonify(report)

    # ------------------------------------------------------------------ export
    @app.get("/api/export.csv")
    def export_csv():
        rows = db.export_rows(client_id())
        buf = io.StringIO()
        cols = ["id", "created_at", "category", "question", "overall", "relevance", "completeness",
                "correctness", "terminology", "clarity", "band", "seconds", "session_id", "answer"]
        writer = csv.DictWriter(buf, fieldnames=cols)
        writer.writeheader()
        for r in rows:  # neutralise spreadsheet formula injection in free text
            for k in ("question", "answer"):
                if str(r[k]).startswith(("=", "+", "-", "@")):
                    r[k] = "'" + r[k]
            writer.writerow(r)
        return Response(buf.getvalue(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=interview_attempts.csv"})

    return app


app = create_app() if os.getenv("IAE_LAZY") != "1" else None

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")),
            debug=os.getenv("FLASK_DEBUG", "0") == "1")
