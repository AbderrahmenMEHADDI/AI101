"""

Replace ``generate_quiz`` with the real generator (chunks, prompts, Ollama, retry).
Call ``validate_quiz`` inside the retry loop. Use QUIZ_SIZE, TYPE_MIX and MAX_RETRIES
from quiz_generator.quiz_schema.

The API in app/backend/api/routes/quiz.py calls this function.
"""

from quiz_generator.quiz_schema import QuizGenerationError


def generate_quiz(chapters: list[int], difficulty: str):
    """Return a Quiz. Raise QuizGenerationError if nothing valid can be produced."""
    raise QuizGenerationError(
        "generate_quiz is not connected yet. "
    )
