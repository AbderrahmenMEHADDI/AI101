"""Score a submitted quiz. One point per correct answer, no partial credit."""

import re


def score_quiz(quiz, student_answers) -> dict:
    """Compare the student's choices with the answers stored on the server.

    ``student_answers`` maps question_id to the choice, for example
    {"q1": "B", "q8": "False"}. A missing answer scores 0.

    Returns {"score", "total", "per_question"}.
    """
    quiz = quiz.model_dump() if hasattr(quiz, "model_dump") else quiz
    student_answers = student_answers or {}
    per_question = []
    score = 0

    for question in quiz.get("questions") or []:
        expected = _normalize(question, question.get("answer"))
        given_raw = student_answers.get(question.get("question_id"))
        given = _normalize(question, given_raw) if given_raw is not None else ""
        correct = bool(given) and given == expected
        points = 1 if correct else 0
        score += points
        per_question.append({
            "question_id": question.get("question_id"),
            "correct": correct,
            "points": points,
            "your_answer": given_raw,
            "answer": question.get("answer"),
            "explanation": question.get("explanation", ""),
        })

    return {
        "score": score,
        "total": len(per_question),
        "per_question": per_question,
    }


def hide_answers(quiz) -> dict:
    """Quiz sent to the browser before submit. Answers and explanations are removed."""
    data = quiz.model_dump() if hasattr(quiz, "model_dump") else quiz
    return {
        "quiz_id": data.get("quiz_id"),
        "chapters": data.get("chapters", []),
        "difficulty": data.get("difficulty"),
        "warnings": list(data.get("warnings") or []),
        "questions": [
            {
                "question_id": question.get("question_id"),
                "type": question.get("type"),
                "chapter": question.get("chapter"),
                "topic": question.get("topic"),
                "difficulty": question.get("difficulty"),
                "question": question.get("question"),
                "options": question.get("options"),
            }
            for question in (data.get("questions") or [])
        ],
    }


def _normalize(question: dict, value) -> str:
    text = "" if value is None else str(value).strip()
    if question.get("type") == "multiple_choice":
        match = re.match(r"^([A-Da-d])\b", text)
        return match.group(1).upper() if match else text.upper()
    if text.casefold() == "true":
        return "True"
    if text.casefold() == "false":
        return "False"
    return text
