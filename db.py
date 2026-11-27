"""SQLite persistence for attempts and progress analytics (no ORM, stdlib only)."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    client_id TEXT NOT NULL,
    question_id TEXT NOT NULL,
    category TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    overall INTEGER NOT NULL,
    relevance INTEGER, completeness INTEGER, correctness INTEGER,
    terminology INTEGER, clarity INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_attempts_client ON attempts (client_id, id);
CREATE TABLE IF NOT EXISTS reviews (
    client_id TEXT NOT NULL, question_id TEXT NOT NULL,
    ease REAL NOT NULL DEFAULT 2.5, interval INTEGER NOT NULL DEFAULT 0, reps INTEGER NOT NULL DEFAULT 0,
    due TEXT NOT NULL, last_score INTEGER,
    PRIMARY KEY (client_id, question_id)
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, client_id TEXT NOT NULL, plan TEXT NOT NULL, position INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL DEFAULT (datetime('now')), finished_at TEXT
);
"""
MIGRATIONS = {"session_id": "TEXT", "gaps": "TEXT", "band": "INTEGER", "seconds": "INTEGER"}


class Database:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False) if self.path == ":memory:" else None
        with self._conn() as c:
            c.executescript(SCHEMA)
            have = {r["name"] for r in c.execute("PRAGMA table_info(attempts)")}
            for col, typ in MIGRATIONS.items():  # lightweight migration for older databases
                if col not in have:
                    c.execute(f"ALTER TABLE attempts ADD COLUMN {col} {typ}")

    def _conn(self) -> sqlite3.Connection:
        conn = self._memory_conn or sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def add_attempt(self, client_id: str, question_id: str, result: dict, answer: str,
                    session_id: str | None = None, seconds: int | None = None) -> int:
        dims = {d["key"]: d["score"] for d in result["dimensions"]}
        gaps = [k["name"] for k in result.get("keypoints", []) if k["status"] in ("missing", "partial", "contradicted")]
        band = (result.get("confidence") or {}).get("band")
        with self._conn() as c:
            cur = c.execute(
                "INSERT INTO attempts (client_id, question_id, category, question, answer, overall,"
                " relevance, completeness, correctness, terminology, clarity, session_id, gaps, band, seconds)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (client_id, question_id, result["category"], result["question"], answer,
                 result["overall"], dims.get("relevance"), dims.get("completeness"),
                 dims.get("correctness"), dims.get("terminology"), dims.get("clarity"),
                 session_id, json.dumps(gaps), band, seconds))
            return cur.lastrowid

    # ------------------------------------------------------------------ spaced repetition
    def get_review(self, client_id: str, question_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM reviews WHERE client_id=? AND question_id=?",
                          (client_id, question_id)).fetchone()
        return dict(r) if r else None

    def save_review(self, client_id: str, question_id: str, state: dict, score: int) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO reviews (client_id, question_id, ease, interval, reps, due, last_score)"
                      " VALUES (?,?,?,?,?,?,?) ON CONFLICT(client_id, question_id) DO UPDATE SET"
                      " ease=excluded.ease, interval=excluded.interval, reps=excluded.reps,"
                      " due=excluded.due, last_score=excluded.last_score",
                      (client_id, question_id, state["ease"], state["interval"], state["reps"],
                       state["due"], score))

    def due_reviews(self, client_id: str, today: str) -> list[dict]:
        """Questions whose review date has arrived, most overdue (then lowest score) first."""
        with self._conn() as c:
            rows = c.execute("SELECT question_id, due, last_score, reps FROM reviews"
                             " WHERE client_id=? AND due<=? ORDER BY due, last_score", (client_id, today)).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ sessions
    def create_session(self, client_id: str, session_id: str, plan: list[str]) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO sessions (id, client_id, plan) VALUES (?,?,?)",
                      (session_id, client_id, json.dumps(plan)))

    def get_session(self, client_id: str, session_id: str) -> dict | None:
        with self._conn() as c:
            r = c.execute("SELECT * FROM sessions WHERE id=? AND client_id=?", (session_id, client_id)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["plan"] = json.loads(d["plan"])
        return d

    def advance_session(self, session_id: str, position: int, finished: bool) -> None:
        with self._conn() as c:
            c.execute("UPDATE sessions SET position=?, finished_at=CASE WHEN ? THEN datetime('now') ELSE finished_at END"
                      " WHERE id=?", (position, int(finished), session_id))

    def session_attempts(self, client_id: str, session_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT * FROM attempts WHERE client_id=? AND session_id=? ORDER BY id",
                             (client_id, session_id)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["gaps"] = json.loads(d["gaps"]) if d.get("gaps") else []
            out.append(d)
        return out

    def export_rows(self, client_id: str) -> list[dict]:
        with self._conn() as c:
            rows = c.execute("SELECT id, created_at, category, question, overall, relevance, completeness,"
                             " correctness, terminology, clarity, band, seconds, session_id, answer"
                             " FROM attempts WHERE client_id=? ORDER BY id", (client_id,)).fetchall()
        return [dict(r) for r in rows]

    def history(self, client_id: str, limit: int = 20) -> list[dict]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT id, question_id, category, question, overall, relevance, completeness,"
                " correctness, terminology, clarity, created_at FROM attempts"
                " WHERE client_id=? ORDER BY id DESC LIMIT ?", (client_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def clear(self, client_id: str) -> None:
        with self._conn() as c:
            for table in ("attempts", "reviews", "sessions"):
                c.execute(f"DELETE FROM {table} WHERE client_id=?", (client_id,))

    def analytics(self, client_id: str) -> dict:
        with self._conn() as c:
            tot = c.execute("SELECT COUNT(*) n, AVG(overall) a, MAX(overall) b FROM attempts"
                            " WHERE client_id=?", (client_id,)).fetchone()
            cats = c.execute("SELECT category, COUNT(*) n, AVG(overall) avg FROM attempts"
                             " WHERE client_id=? GROUP BY category ORDER BY avg", (client_id,)).fetchall()
            trend = c.execute("SELECT overall FROM (SELECT id, overall FROM attempts WHERE client_id=?"
                              " ORDER BY id DESC LIMIT 20) ORDER BY id", (client_id,)).fetchall()
            dims = c.execute("SELECT AVG(relevance) relevance, AVG(completeness) completeness,"
                             " AVG(correctness) correctness, AVG(terminology) terminology,"
                             " AVG(clarity) clarity FROM attempts WHERE client_id=?", (client_id,)).fetchone()
        return {
            "attempts": tot["n"], "average": round(tot["a"]) if tot["a"] is not None else None,
            "best": tot["b"],
            "categories": [{"category": r["category"], "attempts": r["n"], "average": round(r["avg"])} for r in cats],
            "trend": [r["overall"] for r in trend],
            "dimensions": {k: (round(v) if v is not None else None) for k, v in dict(dims).items()},
        }

    def attempted_ids(self, client_id: str) -> dict[str, int]:
        """question_id -> latest overall score."""
        with self._conn() as c:
            rows = c.execute("SELECT question_id, overall FROM attempts WHERE client_id=? ORDER BY id",
                             (client_id,)).fetchall()
        return {r["question_id"]: r["overall"] for r in rows}
