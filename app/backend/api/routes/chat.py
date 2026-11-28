"""
Chat routes — Conversational tutoring chatbot powered by RAG.
"""

import sqlite3
from urllib.error import URLError

from app.backend.services.chat_service import ChatService
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

router = APIRouter()


class ChatRequest(BaseModel):
    """Incoming chat message from the student."""
    message: str
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    """Chatbot response with sources."""
    response: str
    sources: list[str] = []
    conversation_id: str


@router.post("/", response_model=ChatResponse)
async def send_message(request: ChatRequest):
    """
    Send a message to the AI tutoring chatbot.
    The response is grounded in course materials via RAG.
    """
    try:
        return ChatResponse(**await ChatService().generate_response(request.message, request.conversation_id))
    except (sqlite3.OperationalError, URLError, TimeoutError) as exc:
        raise HTTPException(status_code=503, detail="Course index or model server unavailable.") from exc
