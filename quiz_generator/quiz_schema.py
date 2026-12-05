"""Quiz JSON shape agreed in the work plan.

A quiz always has QUIZ_SIZE questions: 7 multiple choice and 3 true/false.
The student only chooses the chapters and the difficulty.
"""

from typing import Literal, Optional

from pydantic import BaseModel, Field


QUIZ_SIZE = 10
TYPE_MIX = {"multiple_choice": 7, "true_false": 3}
MAX_RETRIES = 3

DIFFICULTIES = ("easy", "medium", "hard")

# How far a question's difficulty may be from the difficulty the student chose.
# 0 = every question must have the chosen difficulty (current setting).
# 1 = neighbouring levels are allowed (an easy quiz may hold medium questions, never hard).
# None = off: only the label itself is checked.
DIFFICULTY_MAX_GAP = 0
QUESTION_TYPES = ("multiple_choice", "true_false")

# Two questions at or above this cosine similarity are near-duplicates.
# Tune this with the team if real quizzes are flagged too often.
DUPLICATE_SIMILARITY_THRESHOLD = 0.90

# Share of the question's content words that must appear in the cited chunks.
SOURCE_SUPPORT_RATIO = 0.25

# Share of the correct option's content words that must appear in the cited chunks
# (multiple choice only). Stricter than SOURCE_SUPPORT_RATIO because it looks at the
# answer alone, so a chunk about a related topic does not pass.
OPTION_SUPPORT_RATIO = 0.5


class QuizGenerationError(Exception):
    """Raised when generate_quiz cannot produce any valid question."""


class Source(BaseModel):
    """A passage the question was written from."""

    doc_id: str
    location: str
    chunk_id: str


class Question(BaseModel):
    """One multiple-choice or true/false question."""

    question_id: str
    type: Literal["multiple_choice", "true_false"]
    chapter: int
    topic: str
    difficulty: Literal["easy", "medium", "hard"]
    question: str
    options: list[str]
    answer: str
    explanation: str
    sources: list[Source]


class GenerationInfo(BaseModel):
    """Filled by Person 1 after the model answers."""

    model: str = ""
    created_at: str = ""


class Quiz(BaseModel):
    """One generated quiz. Correct answers stay on the server until submit."""

    quiz_id: str
    chapters: list[int]
    difficulty: Literal["easy", "medium", "hard"]
    questions: list[Question]
    warnings: list[str] = Field(default_factory=list)
    generation_info: Optional[GenerationInfo] = None