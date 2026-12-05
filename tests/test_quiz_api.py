"""Small API check, no server needed. Run from the repo root:

    python tests/test_quiz_api.py

Needs: pip install fastapi httpx
"""

import copy
import json
import sys
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI
from fastapi.testclient import TestClient

try:  # use whichever folder your quiz routes file is in
    from app.backend.api.routes import quiz as route
except ImportError:
    from app.backend.routes import quiz as route
from app.backend.services import quiz_service as service

DATA_PATH = ROOT / "quiz_generator" / "data" / "test_questions.json"


def test_quiz_api():
    service.DB_PATH = Path(tempfile.mkdtemp()) / "api_test.db"  # not your real database
    test_quiz = json.loads(DATA_PATH.read_text(encoding="utf-8"))["valid_quiz"]

    def fake_generate_quiz(chapters, difficulty):  # stands in for Person 1's generator
        quiz = copy.deepcopy(test_quiz)
        quiz["quiz_id"] = f"quiz_{uuid.uuid4().hex[:8]}"
        return quiz

    route.generate_quiz = fake_generate_quiz
    app = FastAPI()
    app.include_router(route.router, prefix="/api/quiz")
    client = TestClient(app)

    # generate: 10 questions, no answers sent to the browser
    response = client.post("/api/quiz/generate", json={"chapters": [3], "difficulty": "medium"})
    assert response.status_code == 200
    quiz = response.json()
    assert len(quiz["questions"]) == 10
    assert all("answer" not in q and "explanation" not in q for q in quiz["questions"])

    # submit: score is returned with the correct answers
    result = client.post("/api/quiz/submit", json={
        "quiz_id": quiz["quiz_id"], "student_answers": {"q1": "B", "q2": "A"},
    }).json()
    assert result["score"] == 2 and result["total"] == 10
    assert result["per_question"][0]["answer"] == "B"

    # a second submit returns the first result
    again = client.post("/api/quiz/submit", json={
        "quiz_id": quiz["quiz_id"], "student_answers": {"q1": "B", "q2": "A", "q3": "C"},
    }).json()
    assert again["score"] == 2

    # bad requests
    assert client.post("/api/quiz/submit", json={"quiz_id": "nope", "student_answers": {}}).status_code == 404
    assert client.post("/api/quiz/generate", json={"chapters": [3], "difficulty": "x"}).status_code == 422
    assert client.post("/api/quiz/generate", json={"chapters": [], "difficulty": "easy"}).status_code == 422


if __name__ == "__main__":
    test_quiz_api()
    print("API check passed.")