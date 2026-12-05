"""Quiz routes.

POST /api/quiz/generate   body: {"chapters": [3], "difficulty": "medium"}
POST /api/quiz/submit     body: {"quiz_id": "...", "student_answers": {"q1": "B"}}

Generation itself is Person 1's generate_quiz() in quiz_generator/generate.py.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.backend.services.quiz_service import QuizAlreadyExists, public_quiz, save_quiz, submit_quiz
from quiz_generator.generate import generate_quiz
from quiz_generator.quiz_schema import QuizGenerationError

router = APIRouter()


class QuizGenerateRequest(BaseModel):
    chapters: list[int] = Field(min_length=1)
    difficulty: str


class QuizSubmitRequest(BaseModel):
    quiz_id: str
    student_answers: dict[str, str]


@router.post("/generate")
def create_quiz(request: QuizGenerateRequest):
    """Ask Person 1's generator for a quiz and hide the answers."""
    if request.difficulty not in ("easy", "medium", "hard"):
        raise HTTPException(status_code=422, detail="difficulty must be easy, medium or hard.")
    try:
        quiz = generate_quiz(request.chapters, request.difficulty)
    except QuizGenerationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if hasattr(quiz, "model_dump"):
        quiz = quiz.model_dump()
    if not isinstance(quiz, dict) or not quiz.get("quiz_id") or not quiz.get("questions"):
        raise HTTPException(status_code=422, detail="generate_quiz returned an incomplete quiz.")

    try:
        save_quiz(quiz)
    except QuizAlreadyExists as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return public_quiz(quiz)


@router.post("/submit")
def submit_answers(request: QuizSubmitRequest):
    """Score the stored quiz. The response includes the correct answers."""
    result = submit_quiz(request.quiz_id, request.student_answers)
    if result is None:
        raise HTTPException(status_code=404, detail="Unknown quiz_id. Generate a quiz first.")
    return result