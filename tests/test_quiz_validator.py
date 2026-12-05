"""Run from the repo root:

    python tests/test_quiz_validator.py
"""

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from quiz_generator import hide_answers, score_quiz, validate_quiz

DATA_PATH = ROOT / "quiz_generator" / "data" / "test_questions.json"


def _load():
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def _codes(errors):
    return sorted(error["code"] for error in errors)


def test_valid_quiz():
    data = _load()
    errors = validate_quiz(data["valid_quiz"], data["source_chunks"])
    assert errors == [], errors


def test_broken_questions():
    data = _load()
    for case in data["broken"]:
        quiz = copy.deepcopy(data["valid_quiz"])
        if case.get("drop_last"):
            quiz["questions"].pop()
        else:
            quiz["questions"][case["replace_index"]] = case["question"]
        errors = validate_quiz(quiz, data["source_chunks"])
        assert _codes(errors) == sorted(case["expected_codes"]), f"{case['name']}: {errors}"


def test_score_quiz():
    quiz = _load()["valid_quiz"]
    answers = {
        "q1": "B",
        "q2": "A",
        "q3": "C",
        "q4": "B",
        "q5": "A",
        "q6": "B",
        "q7": "c",
        "q8": "True",
        "q9": "False",
        "q10": "false",
    }
    result = score_quiz(quiz, answers)
    assert result["score"] == 7
    assert result["total"] == 10
    by_id = {item["question_id"]: item for item in result["per_question"]}
    assert by_id["q1"]["correct"] is True
    assert by_id["q1"]["points"] == 1
    assert by_id["q7"]["correct"] is True
    assert by_id["q8"]["correct"] is False
    assert by_id["q8"]["answer"] == "False"
    assert by_id["q10"]["correct"] is False

    missed = score_quiz(quiz, {})
    assert missed["score"] == 0
    assert missed["total"] == 10


def test_hide_answers():
    quiz = _load()["valid_quiz"]
    public = hide_answers(quiz)
    assert public["quiz_id"] == quiz["quiz_id"]
    assert len(public["questions"]) == 10
    for question in public["questions"]:
        assert "answer" not in question
        assert "explanation" not in question
        assert "options" in question
    assert quiz["questions"][0]["answer"] == "B"


def test_duplicate_question_id():
    data = _load()
    quiz = copy.deepcopy(data["valid_quiz"])
    quiz["questions"][1]["question_id"] = "q1"
    errors = validate_quiz(quiz, data["source_chunks"])
    assert _codes(errors) == ["BAD_VALUE"], errors


def test_questions_must_have_the_chosen_difficulty():
    data = _load()
    quiz = copy.deepcopy(data["valid_quiz"])  # a medium quiz, every question medium
    assert validate_quiz(quiz, data["source_chunks"]) == []

    quiz["questions"][2]["difficulty"] = "hard"  # one off-level question
    errors = validate_quiz(quiz, data["source_chunks"])
    assert [(e["question_id"], e["code"]) for e in errors] == [("q3", "BAD_VALUE")], errors

    quiz = copy.deepcopy(data["valid_quiz"])
    quiz["difficulty"] = "easy"  # medium questions in an easy quiz
    errors = validate_quiz(quiz, data["source_chunks"])
    assert len(errors) == 10 and _codes(errors) == ["BAD_VALUE"] * 10, errors


def test_difficulty_gap_can_be_relaxed():
    import quiz_generator.quiz_validator as qv

    data = _load()
    quiz = copy.deepcopy(data["valid_quiz"])
    quiz["difficulty"] = "hard"  # all questions are medium
    try:
        qv.DIFFICULTY_MAX_GAP = 1  # neighbouring levels allowed
        assert validate_quiz(quiz, data["source_chunks"]) == []
        quiz["questions"][0]["difficulty"] = "easy"  # easy is two levels from hard
        errors = validate_quiz(quiz, data["source_chunks"])
        assert [(e["question_id"], e["code"]) for e in errors] == [("q1", "BAD_VALUE")], errors
        qv.DIFFICULTY_MAX_GAP = None  # off: any valid label passes
        assert validate_quiz(quiz, data["source_chunks"]) == []
    finally:
        qv.DIFFICULTY_MAX_GAP = 0


def test_wrong_but_related_chunk():
    data = _load()
    quiz = copy.deepcopy(data["valid_quiz"])
    # q1 is about breadth-first search but now cites the depth-first chunk.
    quiz["questions"][0]["sources"][0]["chunk_id"] = "c3p16"
    errors = validate_quiz(quiz, data["source_chunks"])
    assert [(e["question_id"], e["code"]) for e in errors] == [("q1", "ANSWER_NOT_IN_SOURCES")], errors


def test_missing_chapters_gives_one_error():
    data = _load()
    quiz = copy.deepcopy(data["valid_quiz"])
    del quiz["chapters"]
    errors = validate_quiz(quiz, data["source_chunks"])
    assert _codes(errors) == ["MISSING_FIELD"], errors

    quiz["chapters"] = 3  # present but not a list
    errors = validate_quiz(quiz, data["source_chunks"])
    assert _codes(errors) == ["BAD_VALUE"], errors


def test_duplicate_needs_the_same_answer():
    data = _load()
    same_vector = lambda text: [1.0, 0.0]  # fake embedder: every question looks alike

    def flagged(second_answer):
        quiz = copy.deepcopy(data["valid_quiz"])
        first, second = quiz["questions"][0], quiz["questions"][1]
        second["question"] = first["question"].replace("breadth", "depth")
        second["options"] = copy.deepcopy(first["options"])
        second["answer"] = second_answer
        errors = validate_quiz(quiz, data["source_chunks"], embed_fn=same_vector)
        return any(e["code"] == "DUPLICATE_QUESTION" and e["question_id"] == "q2" for e in errors)

    assert flagged("B") is True  # same wording and same correct answer
    assert flagged("A") is False  # same wording but a different correct answer


def main():
    test_valid_quiz()
    test_broken_questions()
    test_score_quiz()
    test_hide_answers()
    test_duplicate_question_id()
    test_questions_must_have_the_chosen_difficulty()
    test_difficulty_gap_can_be_relaxed()
    test_wrong_but_related_chunk()
    test_missing_chapters_gives_one_error()
    test_duplicate_needs_the_same_answer()
    data = _load()
    broken_count = sum(1 for case in data["broken"] if "question" in case)
    valid_count = len(data["valid_quiz"]["questions"])
    print(f"All checks passed ({valid_count} valid + {broken_count} broken questions).")


if __name__ == "__main__":
    main()