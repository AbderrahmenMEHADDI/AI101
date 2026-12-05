"""Stores generated quizzes and submissions in SQLite.

The browser never receives the correct answers from /api/quiz/generate.
/api/quiz/submit reads the stored quiz, scores it and records the result.
The data survives server restarts and is shared by all server workers.
"""

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from quiz_generator.scoring import hide_answers, score_quiz

# quiz_service.py is at <repo>/app/backend/services/, so parents[3] is the repo root.
REPO_ROOT = Path(__file__).resolve().parents[3]
DB_PATH = Path(os.getenv("QUIZ_DB_PATH", REPO_ROOT / "data" / "quiz.db"))


class QuizAlreadyExists(Exception):
    """Raised when a quiz_id is already stored. Generate a new, unique id instead."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS quizzes (
    quiz_id     TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    chapters    TEXT NOT NULL,   -- JSON list
    difficulty  TEXT NOT NULL,
    quiz_json   TEXT NOT NULL    -- the full quiz, with answers
);
CREATE TABLE IF NOT EXISTS submissions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    quiz_id       TEXT NOT NULL REFERENCES quizzes(quiz_id),
    submitted_at  TEXT NOT NULL,
    score         INTEGER NOT NULL,
    total         INTEGER NOT NULL,
    answers_json  TEXT NOT NULL,
    result_json   TEXT NOT NULL
);
DROP INDEX IF EXISTS idx_submissions_quiz;
-- A quiz can be submitted only once: a second submit returns the first result.
CREATE UNIQUE INDEX IF NOT EXISTS idx_submissions_one_per_quiz ON submissions(quiz_id);
"""


def _connect() -> sqlite3.Connection:
    # One short-lived connection per call: safe with FastAPI's thread pool.
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(_SCHEMA)
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save_quiz(quiz: dict) -> None:
    try:
        with closing(_connect()) as conn, conn:
            conn.execute(
                "INSERT INTO quizzes (quiz_id, created_at, chapters, difficulty, quiz_json) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    quiz["quiz_id"], _now(), json.dumps(quiz.get("chapters", [])),
                    quiz.get("difficulty", ""), json.dumps(quiz),
                ),
            )
    except sqlite3.IntegrityError as exc:
        raise QuizAlreadyExists(f"quiz_id '{quiz['quiz_id']}' already exists.") from exc


def get_quiz(quiz_id: str) -> dict | None:
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT quiz_json FROM quizzes WHERE quiz_id = ?", (quiz_id,)
        ).fetchone()
    return json.loads(row[0]) if row else None


def submit_quiz(quiz_id: str, student_answers: dict) -> dict | None:
    quiz = get_quiz(quiz_id)
    if quiz is None:
        return None
    result = score_quiz(quiz, student_answers)
    try:
        with closing(_connect()) as conn, conn:
            conn.execute(
                "INSERT INTO submissions (quiz_id, submitted_at, score, total, answers_json, result_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    quiz_id, _now(), result["score"], result["total"],
                    json.dumps(student_answers), json.dumps(result),
                ),
            )
    except sqlite3.IntegrityError:
        # Already submitted: return the first result, so seeing the answers
        # cannot be used to resubmit for a better score.
        return _first_result(quiz_id)
    return result


def _first_result(quiz_id: str) -> dict:
    with closing(_connect()) as conn:
        row = conn.execute(
            "SELECT result_json FROM submissions WHERE quiz_id = ?", (quiz_id,)
        ).fetchone()
    return json.loads(row[0])


def public_quiz(quiz: dict) -> dict:
    return hide_answers(quiz)