"""Answer course questions using the active student corpus."""
from asyncio import to_thread
from uuid import uuid4

from rag_ingestion.generation.course_chat import answer


class ChatService:
    async def generate_response(self, message: str, conversation_id: str | None = None) -> dict:
        result = await to_thread(answer, message)
        return {**result, "conversation_id": conversation_id or str(uuid4())}
