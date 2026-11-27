"""Run:  python -m unittest discover -s tests -v
Real neural models are replaced with small stubs so the advanced code paths are tested offline."""
import os, sys, tempfile, unittest
os.environ["IAE_LAZY"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import create_app  # noqa: E402
from engine import AnswerScorer, ModelHub, load_questions  # noqa: E402
from engine.backends import TfidfEmbedder  # noqa: E402
from engine.llm import parse_judge_json  # noqa: E402

QS = load_questions()
CORPUS = [q["reference"] for q in QS] + [c["description"] for q in QS for c in q["concepts"]]
GOOD = ("Lists are mutable so you can change elements in place, but tuples are immutable and cannot be "
        "modified after creation. Tuples are hashable, so they can be dictionary keys, and they are faster "
        "and use less memory. Use tuples for fixed data and lists for data that changes.")
WEAK = "Both are used to store things in Python and they look a bit different."
SWAPPED = ("Tuples are mutable so you can change them in place, and lists are immutable. "
           "Lists are hashable so they can be dictionary keys.")


class FakeNli:
    """Flags a contradiction when the premise says tuples are mutable; else entails if words overlap."""
    name = "fake-nli"

    def probs(self, pairs):
        out = []
        for premise, hyp in pairs:
            p = premise.lower()
            if "tuples are mutable" in p and "tuples are immutable" in hyp.lower():
                out.append({"entail": 0.02, "neutral": 0.08, "contra": 0.90})
            else:
                overlap = len(set(p.split()) & set(hyp.lower().split())) / max(1, len(set(hyp.lower().split())))
                e = min(0.9, overlap)
                out.append({"entail": e, "neutral": 1 - e, "contra": 0.0})
        return out


class FakeCross:
    name = "fake-cross"
    def score(self, a, b): return 0.8


class FakeJudge:
    name = "fake-claude"
    def grade(self, *a, **k):
        return {"overall": 100, "rubric": {"relevance": 100}, "strengths": [], "improvements": [],
                "model_answer": "ideal", "follow_up": "why?"}


def make_scorer(**hub_kw):
    hub = ModelHub(TfidfEmbedder(CORPUS), **hub_kw)
    return AnswerScorer(hub, QS, judge=hub_kw.pop("judge", None))


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.s = make_scorer()
        self.q = self.s.bank["py-list-tuple"]

    def test_good_beats_weak(self):
        good, weak = self.s.evaluate(GOOD, self.q)["overall"], self.s.evaluate(WEAK, self.q)["overall"]
        self.assertGreater(good, weak + 40)
        self.assertGreaterEqual(good, 80)

    def test_correctness_unavailable_without_nli(self):
        keys = [d["key"] for d in self.s.evaluate(GOOD, self.q)["dimensions"]]
        self.assertNotIn("correctness", keys)

    def test_weights_renormalise(self):
        total = sum(d["weight"] for d in self.s.evaluate(GOOD, self.q)["dimensions"])
        self.assertAlmostEqual(total, 1.0, places=2)

    def test_every_reference_scores_high(self):
        for q in QS:
            self.assertGreaterEqual(self.s.evaluate(q["reference"], q)["overall"], 80, q["id"])

    def test_missing_points_reported(self):
        rows = self.s.evaluate(WEAK, self.q)["keypoints"]
        self.assertTrue(all(r["status"] == "missing" for r in rows))

    def test_off_topic(self):
        wrong = ("A database index is a B-tree data structure that avoids a full table scan, which speeds up "
                 "reads but makes writes slower because the index must be updated and uses extra storage.")
        self.assertIsNotNone(self.s.evaluate(wrong, self.q)["off_topic"])


class AdvancedPathTests(unittest.TestCase):
    def test_nli_catches_swapped_facts(self):
        s = make_scorer(nli=FakeNli())
        r = s.evaluate(SWAPPED, s.bank["py-list-tuple"])
        self.assertIn("contradicted", [k["status"] for k in r["keypoints"]])
        self.assertLessEqual(r["overall"], 70)
        self.assertTrue(any(a["level"] == "bad" for a in r["alerts"]))
        corr = next(d for d in r["dimensions"] if d["key"] == "correctness")
        self.assertLess(corr["score"], 100)

    def test_nli_does_not_penalise_good_answer(self):
        s = make_scorer(nli=FakeNli())
        r = s.evaluate(GOOD, s.bank["py-list-tuple"])
        self.assertNotIn("contradicted", [k["status"] for k in r["keypoints"]])
        self.assertGreaterEqual(r["overall"], 80)

    def test_cross_encoder_blended(self):
        r = make_scorer(cross=FakeCross()).evaluate(GOOD, QS[0])
        self.assertIn("cross-encoder", r["dimensions"][0]["note"])

    def test_llm_judge_blends_and_survives_failure(self):
        hub = ModelHub(TfidfEmbedder(CORPUS))
        r = AnswerScorer(hub, QS, judge=FakeJudge(), llm_weight=0.5).evaluate(WEAK, QS[0])
        self.assertEqual(r["overall"], round(0.5 * r["local_overall"] + 50))

        class Broken:
            def grade(self, *a, **k): raise RuntimeError("boom")
        r2 = AnswerScorer(hub, QS, judge=Broken()).evaluate(GOOD, QS[0])
        self.assertIn("error", r2["judge"])
        self.assertEqual(r2["overall"], r2["local_overall"])

    def test_judge_json_parsing(self):
        out = parse_judge_json('Sure! {"overall": 88.4, "rubric": {"clarity": 70}, "strengths": ["a"], '
                               '"improvements": [], "model_answer": "x", "follow_up": "y"}')
        self.assertEqual(out["overall"], 88)
        with self.assertRaises(ValueError):
            parse_judge_json("no json here")


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = create_app(make_scorer(nli=FakeNli()), db_path=os.path.join(self.tmp.name, "t.db"))
        self.c = self.app.test_client()

    def tearDown(self): self.tmp.cleanup()

    def post(self, **kw): return self.c.post("/api/evaluate", json=kw)

    def test_basic_endpoints(self):
        self.assertEqual(self.c.get("/").status_code, 200)
        self.assertEqual(self.c.get("/api/health").get_json()["status"], "ok")
        self.assertEqual(self.c.get("/api/config").get_json()["nli"], "fake-nli")
        qs = self.c.get("/api/questions").get_json()
        self.assertEqual(len(qs), len(QS)); self.assertNotIn("reference", qs[0])

    def test_validation(self):
        self.assertEqual(self.post(question_id="py-list-tuple", answer="hi").status_code, 400)
        self.assertEqual(self.post(question_id="zzz", answer=GOOD).status_code, 404)
        self.assertEqual(self.post(answer=GOOD, custom={"question": "x", "reference": "short"}).status_code, 400)

    def test_history_and_analytics(self):
        self.post(question_id="py-list-tuple", answer=GOOD)
        self.post(question_id="py-list-tuple", answer=WEAK)
        a = self.c.get("/api/analytics").get_json()
        self.assertEqual(a["attempts"], 2); self.assertEqual(len(a["trend"]), 2)
        self.assertEqual(a["categories"][0]["category"], "Python")
        self.assertEqual(len(self.c.get("/api/history").get_json()), 2)
        self.c.delete("/api/history")
        self.assertEqual(self.c.get("/api/analytics").get_json()["attempts"], 0)

    def test_clients_are_isolated(self):
        self.post(question_id="py-list-tuple", answer=GOOD)
        other = self.app.test_client()
        self.assertEqual(other.get("/api/analytics").get_json()["attempts"], 0)

    def test_next_targets_weakest_topic(self):
        self.post(question_id="py-list-tuple", answer=GOOD)          # strong Python
        self.post(question_id="db-acid", answer=WEAK)                # weak Databases
        nxt = self.c.get("/api/next").get_json()
        self.assertEqual(nxt["question"]["category"], "Databases")

    def test_custom_question_auto_keypoints(self):
        r = self.post(answer="Normalization removes redundancy by splitting data into related tables using normal forms.",
                      custom={"question": "What is normalization?",
                              "reference": "Normalization organizes tables to reduce redundancy. It avoids update anomalies by using normal forms."})
        self.assertEqual(r.status_code, 200)
        self.assertGreaterEqual(len(r.get_json()["keypoints"]), 2)


if __name__ == "__main__":
    unittest.main()
