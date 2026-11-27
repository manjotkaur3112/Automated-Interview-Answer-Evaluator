"""Tests for spaced repetition, follow-ups, confidence, sessions, reports and export."""
import os, random, sys, tempfile, unittest
from datetime import date

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_engine import GOOD, QS, WEAK, FakeNli, create_app, make_scorer  # noqa: E402

from engine.followup import build_followup  # noqa: E402
from engine.planner import build_report, plan_session, readiness  # noqa: E402
from engine.srs import next_state, quality_from_score  # noqa: E402


class SrsTests(unittest.TestCase):
    def test_quality_mapping_is_monotonic(self):
        qs = [quality_from_score(s) for s in range(0, 101, 5)]
        self.assertEqual(qs, sorted(qs))
        self.assertEqual(quality_from_score(95), 5)
        self.assertEqual(quality_from_score(10), 0)

    def test_interval_grows_on_success_and_resets_on_failure(self):
        today = date(2026, 1, 1)
        s1 = next_state(2.5, 0, 0, 92, today)
        s2 = next_state(s1["ease"], s1["interval"], s1["reps"], 92, today)
        s3 = next_state(s2["ease"], s2["interval"], s2["reps"], 92, today)
        self.assertEqual((s1["interval"], s2["interval"]), (1, 3))
        self.assertGreater(s3["interval"], s2["interval"])
        fail = next_state(s3["ease"], s3["interval"], s3["reps"], 20, today)
        self.assertEqual((fail["interval"], fail["reps"]), (1, 0))
        self.assertEqual(fail["due"], "2026-01-02")

    def test_ease_never_below_floor(self):
        ease = 2.5
        for _ in range(30):
            ease = next_state(ease, 1, 0, 0)["ease"]
        self.assertGreaterEqual(ease, 1.3)


class FollowupAndConfidenceTests(unittest.TestCase):
    def setUp(self):
        self.s = make_scorer()
        self.q = self.s.bank["py-list-tuple"]

    def test_followup_targets_a_gap(self):
        r = self.s.evaluate(WEAK, self.q)
        f = r["followup"]
        self.assertIsNotNone(f)
        self.assertIn(f["focus"], [k["name"] for k in r["keypoints"]])
        self.assertTrue(f["question"].endswith(("?", ".")))
        self.assertGreater(len(f["reference"].split()), 3)

    def test_no_followup_when_nothing_missing(self):
        self.assertIsNone(build_followup([{"name": "a", "text": "b", "status": "covered", "sim": 1}]))

    def test_contradiction_is_prioritised(self):
        rows = [{"name": "m", "text": "x", "status": "missing", "sim": 0.0},
                {"name": "c", "text": "y", "status": "contradicted", "sim": 0.9}]
        self.assertEqual(build_followup(rows)["focus"], "c")

    def test_confidence_band(self):
        short = self.s.evaluate("Lists change and tuples do not.", self.q)["confidence"]
        full = self.s.evaluate(GOOD, self.q)["confidence"]
        self.assertIn("very short answer", short["reasons"])
        self.assertGreater(short["band"], full["band"] - 1)
        self.assertLessEqual(short["band"], 25)
        self.assertIn(full["level"], ("high", "medium", "low"))

    def test_judge_disagreement_widens_band(self):
        from test_engine import FakeJudge
        from engine import AnswerScorer, ModelHub
        from engine.backends import TfidfEmbedder
        from test_engine import CORPUS
        hub = ModelHub(TfidfEmbedder(CORPUS))
        agree = AnswerScorer(hub, QS, judge=FakeJudge()).evaluate(GOOD, QS[0])["confidence"]
        clash = AnswerScorer(hub, QS, judge=FakeJudge()).evaluate(WEAK, QS[0])["confidence"]
        self.assertTrue(any("LLM judge" in r for r in clash["reasons"]))
        self.assertFalse(any("LLM judge" in r for r in agree["reasons"]))


class PlannerTests(unittest.TestCase):
    PUBLIC = [{"id": q["id"], "category": q["category"], "difficulty": q["difficulty"], "question": q["question"]} for q in QS]

    def test_plan_size_unique_and_easy_to_hard(self):
        plan = plan_session(self.PUBLIC, {}, [], [], n=6, rng=random.Random(1))
        self.assertEqual(len(plan), 6); self.assertEqual(len(set(plan)), 6)
        rank = {"Easy": 0, "Medium": 1, "Hard": 2}
        d = {q["id"]: rank[q["difficulty"]] for q in self.PUBLIC}
        self.assertEqual([d[i] for i in plan], sorted(d[i] for i in plan))

    def test_due_reviews_come_first_but_capped(self):
        due = [q["id"] for q in self.PUBLIC[:6]]
        seen = {i: 40 for i in due}  # anything due has been attempted before
        plan = plan_session(self.PUBLIC, seen, due, [], n=4, rng=random.Random(2))
        self.assertEqual(len(set(plan) & set(due)), 2)  # n // 2

    def test_category_filter_and_weak_topic_priority(self):
        plan = plan_session(self.PUBLIC, {}, [], [], n=3, category="Databases", rng=random.Random(3))
        self.assertTrue(all(next(q for q in self.PUBLIC if q["id"] == i)["category"] == "Databases" for i in plan))
        seen = {q["id"]: 90 for q in self.PUBLIC if q["category"] == "Python"}
        plan = plan_session(self.PUBLIC, seen, [], ["Databases"], n=3, rng=random.Random(4))
        cats = [next(q for q in self.PUBLIC if q["id"] == i)["category"] for i in plan]
        self.assertNotIn("Python", cats)

    def test_readiness_labels(self):
        self.assertEqual(readiness(90)[0], "Interview-ready")
        self.assertEqual(readiness(20)[0], "Not ready yet")

    def test_report_aggregation(self):
        att = [{"overall": 90, "category": "Python", "question": "q1", "gaps": [], "relevance": 90, "completeness": 90,
                "correctness": None, "terminology": 80, "clarity": 70, "band": 5, "seconds": 40},
               {"overall": 40, "category": "Databases", "question": "q2", "gaps": ["Isolation", "Durability"],
                "relevance": 50, "completeness": 30, "correctness": None, "terminology": 40, "clarity": 60, "band": 12, "seconds": 80},
               {"overall": 50, "category": "Databases", "question": "q3", "gaps": ["Isolation"],
                "relevance": 55, "completeness": 40, "correctness": None, "terminology": 50, "clarity": 60, "band": 9, "seconds": None}]
        r = build_report(att, {})
        self.assertEqual(r["average"], 60)
        self.assertEqual(r["topics"][0]["category"], "Databases")
        self.assertEqual(r["gaps"][0], {"point": "Isolation", "times": 2, "question": "q2"})
        self.assertNotIn("correctness", r["dimensions"])
        self.assertEqual(r["avg_seconds"], 60)
        self.assertTrue(any("Focus topic: Databases" in p for p in r["plan"]))
        self.assertEqual(build_report([], {}), {"count": 0})


class SessionApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = create_app(make_scorer(nli=FakeNli()), db_path=os.path.join(self.tmp.name, "t.db"))
        self.c = self.app.test_client()

    def tearDown(self): self.tmp.cleanup()

    def test_full_session_flow(self):
        start = self.c.post("/api/session/start", json={"count": 3}).get_json()
        sid = start["session_id"]
        self.assertEqual((start["total"], start["position"], start["done"]), (3, 0, False))
        seen = []
        for i in range(3):
            self.assertNotIn("reference", start["question"])
            seen.append(start["question"]["id"])
            r = self.c.post(f"/api/session/{sid}/answer", json={"answer": WEAK if i else GOOD, "seconds": 30})
            self.assertEqual(r.status_code, 200)
            start = r.get_json()
        self.assertTrue(start["done"]); self.assertEqual(len(set(seen)), 3)
        self.assertEqual(self.c.post(f"/api/session/{sid}/answer", json={"answer": GOOD}).status_code, 409)
        rep = self.c.get(f"/api/session/{sid}/report").get_json()
        self.assertTrue(rep["finished"]); self.assertEqual(rep["count"], 3)
        self.assertEqual(rep["avg_seconds"], 30)
        self.assertTrue(rep["plan"])

    def test_session_validation_and_isolation(self):
        self.assertEqual(self.c.post("/api/session/start", json={"count": "x"}).status_code, 400)
        self.assertEqual(self.c.post("/api/session/start", json={"category": "Nope"}).status_code, 404)
        sid = self.c.post("/api/session/start", json={"count": 99}).get_json()
        self.assertEqual(sid["total"], 10)  # clamped
        other = self.app.test_client()
        self.assertEqual(other.get(f"/api/session/{sid['session_id']}/report").status_code, 404)
        self.assertEqual(self.c.post(f"/api/session/{sid['session_id']}/answer", json={"answer": "hi"}).status_code, 400)

    def test_review_scheduling_and_due_priority(self):
        r = self.c.post("/api/evaluate", json={"question_id": "db-acid", "answer": WEAK}).get_json()
        self.assertIn("next_review", r)
        self.assertEqual(self.c.get("/api/review/due").get_json()["count"], 0)  # due tomorrow, not today
        import db as dbmod
        # force the review to be due and confirm /api/next serves it first
        conn = dbmod.sqlite3.connect(os.path.join(self.tmp.name, "t.db"))
        conn.execute("UPDATE reviews SET due='2000-01-01'"); conn.commit(); conn.close()
        self.assertEqual(self.c.get("/api/review/due").get_json()["count"], 1)
        nxt = self.c.get("/api/next").get_json()
        self.assertEqual(nxt["question"]["id"], "db-acid"); self.assertIn("Review due", nxt["reason"])

    def test_custom_questions_do_not_create_reviews(self):
        self.c.post("/api/evaluate", json={"answer": "Normalization removes redundancy by splitting tables.",
                    "custom": {"question": "What is normalization?",
                               "reference": "Normalization organizes tables to reduce redundancy. It avoids update anomalies."}})
        conn = __import__("sqlite3").connect(os.path.join(self.tmp.name, "t.db"))
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0], 0); conn.close()

    def test_csv_export_and_formula_guard(self):
        self.c.post("/api/evaluate", json={"question_id": "py-list-tuple", "answer": "=HYPERLINK(\"x\") lists are mutable tuples are immutable"})
        resp = self.c.get("/api/export.csv")
        self.assertEqual(resp.mimetype, "text/csv")
        lines = resp.get_data(as_text=True).splitlines()
        self.assertTrue(lines[0].startswith("id,created_at,category"))
        self.assertIn("'=HYPERLINK", lines[1])
        self.c.delete("/api/history")
        self.assertEqual(len(self.c.get("/api/export.csv").get_data(as_text=True).splitlines()), 1)

    def test_old_database_is_migrated(self):
        import sqlite3, db as dbmod
        path = os.path.join(self.tmp.name, "old.db")
        conn = sqlite3.connect(path)
        conn.execute("CREATE TABLE attempts (id INTEGER PRIMARY KEY AUTOINCREMENT, client_id TEXT NOT NULL, question_id TEXT NOT NULL,"
                     " category TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL, overall INTEGER NOT NULL,"
                     " relevance INTEGER, completeness INTEGER, correctness INTEGER, terminology INTEGER, clarity INTEGER,"
                     " created_at TEXT NOT NULL DEFAULT (datetime('now')))")
        conn.commit(); conn.close()
        d = dbmod.Database(path)
        cols = {r[1] for r in sqlite3.connect(path).execute("PRAGMA table_info(attempts)")}
        self.assertTrue({"session_id", "gaps", "band", "seconds"} <= cols)
        self.assertEqual(d.history("x"), [])


if __name__ == "__main__":
    unittest.main()
