"""Quiz structure, validation and scoring (Person 2).

Person 1 imports these and fills in ``quiz_generator/generate.py``.
"""

from quiz_generator.quiz_schema import (
    MAX_RETRIES, #Maximum number of attempts to generate a valid quiz.
    QUIZ_SIZE,
    TYPE_MIX,
    Question, #Structure and fields of one question.
    Quiz, #Structure and fields of the complete quiz. 
    QuizGenerationError, #Custom error raised when quiz generation fails.
    Source, #	Information identifying the source document and chunk supporting a question.
)
from quiz_generator.quiz_validator import validate_quiz
from quiz_generator.scoring import hide_answers, score_quiz

__all__ = [
    "MAX_RETRIES",
    "QUIZ_SIZE",
    "TYPE_MIX",
    "Question",
    "Quiz",
    "QuizGenerationError",
    "Source",
    "hide_answers",
    "score_quiz",
    "validate_quiz",
]
