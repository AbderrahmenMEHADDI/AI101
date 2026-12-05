"""Run from the repo root:

    python tests/test_quiz_service.py
"""

import copy
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.backend.services import quiz_service as service

DATA_PATH = ROOT / "quiz_generator" / "data" / "test_questions.json"


def _fresh_db():
    service.DB_PATH = Path(tempfile.mkdtemp()) / "quiz_test.db"


def _quiz():
    return copy.deepcopy(json.loads(DATA_PATH.read_text(encoding="utf-8"))["valid_quiz"])


def test_save_and_get():
    _fresh_db()
    quiz = _quiz()
    service.save_quiz(quiz)
    assert service.get_quiz(quiz["quiz_id"]) == quiz
    assert service.get_quiz("unknown") is None


def test_same_quiz_id_is_refused():
    _fresh_db()
    quiz = _quiz()
    service.save_quiz(quiz)
    other = copy.deepcopy(quiz)
    other["questions"][0]["answer"] = "A"
    try:
        service.save_quiz(other)
    except service.QuizAlreadyExists:
        pass
    else:
        raise AssertionError("a repeated quiz_id must raise QuizAlreadyExists")
    assert service.get_quiz(quiz["quiz_id"])["questions"][0]["answer"] == "B"


def test_second_submit_returns_the_first_result():
    _fresh_db()
    quiz = _quiz()
    service.save_quiz(quiz)
    first = service.submit_quiz(quiz["quiz_id"], {})
    second = service.submit_quiz(quiz["quiz_id"], {"q1": "B"})
    assert first["score"] == 0
    assert second["score"] == 0  # not 1: the first attempt counts
    assert service.submit_quiz("unknown", {}) is None


def main():
    test_save_and_get()
    test_same_quiz_id_is_refused()
    test_second_submit_returns_the_first_result()
    print("All service checks passed.")


if __name__ == "__main__":
    main()