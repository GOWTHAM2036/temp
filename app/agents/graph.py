from __future__ import annotations

from dataclasses import dataclass, field

from app.memory.store import ConversationMemory
from app.models.schemas import ChatResponse, RetrievalResult
from app.rag.answering import GroundedAnswerPolicy
from app.retrievers.compression import ContextCompressor
from app.retrievers.ensemble import EnsembleRetriever
from app.retrievers.validation import RetrievalValidator


@dataclass
class RAGState:
    question: str
    session_id: str
    trace_id: str
    rewritten_query: str = ""
    retrieved: list[RetrievalResult] = field(default_factory=list)
    verified: bool = False
    response: ChatResponse | None = None


class RAGGraph:
    def __init__(
        self,
        retriever: EnsembleRetriever,
        memory: ConversationMemory,
        validator: RetrievalValidator,
        compressor: ContextCompressor,
        answer_policy: GroundedAnswerPolicy,
    ) -> None:
        self.retriever = retriever
        self.memory = memory
        self.validator = validator
        self.compressor = compressor
        self.answer_policy = answer_policy
        self.langgraph_available = self._langgraph_available()

    async def run(self, question: str, session_id: str, trace_id: str, top_k: int) -> ChatResponse:
        state = RAGState(question=question, session_id=session_id, trace_id=trace_id)
        state = self._rewrite_query(state)
        state = self._retrieve(state, top_k)
        state = self._verify(state)
        state = self._generate(state)
        state = self._validate_citations(state)
        response = state.response or self.answer_policy.fallback(question, trace_id)
        self.memory.add_turn(session_id, "user", question)
        self.memory.add_turn(session_id, "assistant", response.answer)
        return response

    @staticmethod
    def _langgraph_available() -> bool:
        try:
            from langgraph.graph import StateGraph  # noqa: F401
        except ImportError:
            return False
        return True

    def _rewrite_query(self, state: RAGState) -> RAGState:
        context = self.memory.context(state.session_id)
        if context.summary:
            state.rewritten_query = f"{state.question}\nConversation summary: {context.summary[-500:]}"
        else:
            state.rewritten_query = state.question
        return state

    def _retrieve(self, state: RAGState, top_k: int) -> RAGState:
        results = self.retriever.retrieve(state.rewritten_query, top_k=top_k)
        state.retrieved = self.compressor.compress(state.question, results)
        return state

    def _verify(self, state: RAGState) -> RAGState:
        state.retrieved = self.validator.filter(state.retrieved)
        state.verified = self.validator.is_valid(state.retrieved)
        return state

    def _generate(self, state: RAGState) -> RAGState:
        if not state.verified:
            state.response = self.answer_policy.fallback(state.question, state.trace_id)
        else:
            state.response = self.answer_policy.compose_grounded_answer(
                state.question,
                state.retrieved,
                state.trace_id,
            )
        return state

    def _validate_citations(self, state: RAGState) -> RAGState:
        if state.response is None:
            return state
        valid_ids = {result.chunk.metadata.chunk_id for result in state.retrieved}
        state.response.citations = [
            citation for citation in state.response.citations if citation.source_id in valid_ids
        ]
        if not state.response.citations and state.verified:
            state.response.warnings.append("citation_validation_removed_all_sources")
            state.response.confidence = min(state.response.confidence, 0.2)
        return state
