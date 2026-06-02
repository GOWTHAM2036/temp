from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from app.models.schemas import ChatResponse, RetrievalResult, SourceCitation
from app.rag.text_cleaning import sentence_split, tokens


class LLMGenerator(Protocol):
    async def generate(self, prompt: str) -> str:
        raise NotImplementedError


class GeminiGenerator:
    def __init__(self, api_key: str, model: str) -> None:
        self.api_key = api_key
        self.model = model

    async def generate(self, prompt: str) -> str:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise RuntimeError("Gemini generation requires langchain-google-genai") from exc
        llm = ChatGoogleGenerativeAI(model=self.model, google_api_key=self.api_key, temperature=0.1)
        response = await llm.ainvoke(prompt)
        return str(response.content)


@dataclass
class GroundedAnswerPolicy:
    min_confidence: float = 0.2

    def fallback(self, question: str, trace_id: str = "local") -> ChatResponse:
        return ChatResponse(
            answer=(
                "I could not find enough evidence in the uploaded documents to answer that "
                f"reliably: {question}"
            ),
            citations=[],
            confidence=0.0,
            trace_id=trace_id,
            warnings=["insufficient_retrieval_evidence"],
        )

    def compose_grounded_answer(
        self,
        question: str,
        results: list[RetrievalResult],
        trace_id: str,
    ) -> ChatResponse:
        if not results:
            return self.fallback(question, trace_id)
        query_terms = tokens(question)
        selected_sentences: list[str] = []
        citations: list[SourceCitation] = []
        for result in results[:5]:
            sentences = sentence_split(result.chunk.text)
            best = max(
                sentences,
                key=lambda sentence: len(tokens(sentence) & query_terms),
                default=result.chunk.text[:240],
            )
            if best not in selected_sentences:
                selected_sentences.append(best)
            citations.append(
                SourceCitation(
                    source_id=result.chunk.metadata.chunk_id,
                    filename=result.chunk.metadata.filename,
                    page_number=result.chunk.metadata.page_number,
                    section=result.chunk.metadata.section,
                    title=result.chunk.metadata.title,
                    score=result.score,
                    excerpt=result.chunk.text[:360],
                )
            )
        confidence = self._confidence(results, selected_sentences)
        if confidence < self.min_confidence:
            return self.fallback(question, trace_id)
        answer = " ".join(selected_sentences)
        answer = self._attach_citation_markers(answer, citations)
        return ChatResponse(answer=answer, citations=citations, confidence=confidence, trace_id=trace_id)

    @staticmethod
    def _confidence(results: list[RetrievalResult], sentences: list[str]) -> float:
        if not results or not sentences:
            return 0.0
        avg_score = sum(result.score for result in results[:5]) / min(len(results), 5)
        coverage = min(1.0, len(sentences) / 3)
        return round(min(1.0, (avg_score * 0.75) + (coverage * 0.25)), 3)

    @staticmethod
    def _attach_citation_markers(answer: str, citations: list[SourceCitation]) -> str:
        if not citations:
            return answer
        marker = " ".join(f"[{index}]" for index in range(1, min(len(citations), 3) + 1))
        return re.sub(r"\s+", " ", f"{answer.strip()} {marker}").strip()
