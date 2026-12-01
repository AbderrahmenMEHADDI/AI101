# AI101 API reference and endpoint plan

This document describes the current API and the proposed endpoints needed for the learning application. **Planned** endpoints are design proposals, not registered routes. **Placeholder** endpoints are registered but return example or empty results. Interactive documentation at `/api/docs` is generated from the currently registered FastAPI routes; this document does not change it.

## Current endpoints

| Method | Path | Status | Current behavior |
|---|---|---|---|
| GET | `/api/health` | Implemented | Returns `status` and `version`; does not check model or index readiness. |
| POST | `/api/chat/` | Partial | Accepts `message` and optional `conversation_id`; returns `response`, source strings, and an ID. Uses SQLite retrieval and a model server. The ID is not backed by conversation history. |
| POST | `/api/quiz/generate` | Placeholder | Accepts `topic`, `difficulty`, `num_questions`, `question_type`; returns an empty question list. |
| POST | `/api/grading/submit` | Placeholder | Accepts `quiz_id`, `question_id`, `answer`, `answer_type`; returns a placeholder score. |
| GET | `/api/analytics/{student_id}` | Placeholder | Returns empty student performance data. |

The chat endpoint can return HTTP 503 when the course index or model server is unavailable. Other current validation errors use FastAPI's default response format.

## Proposed application endpoints

These contracts are a starting point for implementation and may change during design. All identifiers below are opaque strings. Student ownership and teacher/admin permissions must be checked server-side; a client-supplied student ID is not proof of identity.

### Identity and course navigation

| Method | Path | Purpose | Request / response |
|---|---|---|---|
| GET | `/api/me` | Get the signed-in user and role. | Returns `id`, `name`, `role`. Authentication mechanism is to be decided. |
| GET | `/api/topics` | List available course topics. | Returns topics with `id`, `name`, and optional description. |

### Tutoring and conversations

| Method | Path | Purpose | Request / response |
|---|---|---|---|
| POST | `/api/chat/` | Answer a course question. | Keep current contract; later support stored conversation context and structured citations containing source and location. |
| GET | `/api/conversations` | List the signed-in student's conversations. | Returns conversation IDs, titles, and timestamps; paginated. |
| GET | `/api/conversations/{conversation_id}` | Load a conversation. | Returns messages, timestamps, and citations; restricted to its owner. |
| DELETE | `/api/conversations/{conversation_id}` | Delete a conversation. | Returns 204 on deletion; restricted to its owner. |

### Quizzes and attempts

| Method | Path | Purpose | Request / response |
|---|---|---|---|
| POST | `/api/quiz/generate` | Generate a quiz from approved course material. | Keep existing request fields; return a persisted `quiz_id` and questions without answer keys. Large requests may later require a job API. |
| GET | `/api/quizzes/{quiz_id}` | Retrieve an authorized quiz. | Returns topic, difficulty, questions, options, and points; no answer keys before permitted disclosure. |
| POST | `/api/quizzes/{quiz_id}/attempts` | Start an attempt for the signed-in student. | Returns `attempt_id`, quiz ID, and attempt status. |
| POST | `/api/attempts/{attempt_id}/submit` | Submit all answers and request grading. | Accepts answers keyed by question ID; returns submission status and, when available, a result ID. |
| GET | `/api/attempts/{attempt_id}` | Get attempt status and permitted feedback. | Returns status, answers, scores, and feedback when ready. |
| GET | `/api/attempts` | List the signed-in student's attempts. | Returns paginated attempt summaries. |

### Grading and analytics

| Method | Path | Purpose | Request / response |
|---|---|---|---|
| POST | `/api/grading/submit` | Existing single-answer grading contract. | Placeholder today; its relationship to whole-attempt submission must be settled before implementation. |
| GET | `/api/analytics/{student_id}` | Show progress by topic. | Extend current schema with actual attempts, scores, trends, and strengths/weaknesses; owner or authorized educator only. |

### Educator functions

| Method | Path | Purpose | Request / response |
|---|---|---|---|
| GET | `/api/educator/quizzes/{quiz_id}/rubric` | View answer keys and grading criteria. | Returns criteria and point allocations; educator only. |
| PUT | `/api/educator/quizzes/{quiz_id}/rubric` | Update an answer key or rubric. | Accepts versioned criteria and point allocations; educator only. |
| POST | `/api/educator/attempts/{attempt_id}/review` | Correct or approve grading. | Accepts criterion adjustments and feedback; educator only, with an audit trail. |

## Design decisions before implementation

- Define authentication, session handling, educator roles, and ownership enforcement. No authentication is implemented by this document.
- Decide whether quiz generation and grading are synchronous or use background jobs; if asynchronous, specify polling, failure, retry, and cancellation contracts.
- Define consistent pagination, error bodies, status codes, data retention, and API versioning.
- Decide when answer keys and feedback become visible, how rubrics are versioned, and how regrading affects analytics.
- Restrict retrieval and generated content according to the course policy; never expose restricted source material through citations, quizzes, or training-derived output.
- Treat code submissions as untrusted; any execution requires a separately designed isolation mechanism.

No backend routes or model behavior are implemented by this document.
