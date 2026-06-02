from __future__ import annotations

from app.agents.graph import RAGGraph
from app.models.schemas import ChatResponse


class ChatService:
    def __init__(self, graph: RAGGraph) -> None:
        self.graph = graph

    async def chat(
        self,
        message: str,
        session_id: str,
        top_k: int,
        trace_id: str,
    ) -> ChatResponse:
        return await self.graph.run(
            question=message,
            session_id=session_id,
            trace_id=trace_id,
            top_k=top_k,
        )
