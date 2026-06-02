from pydantic import ValidationError

from app.models.schemas import ChatRequest, SourceCitation


def test_chat_request_requires_non_empty_message() -> None:
    try:
        ChatRequest(message="   ")
    except ValidationError as exc:
        assert "message" in str(exc).lower()
    else:
        raise AssertionError("blank message was accepted")


def test_source_citation_normalizes_score() -> None:
    citation = SourceCitation(source_id="c1", filename="a.pdf", score=1.7, excerpt="hello")

    assert citation.score == 1.0


def test_source_citation_rejects_blank_excerpt() -> None:
    try:
        SourceCitation(source_id="c1", filename="a.pdf", score=0.5, excerpt="")
    except ValidationError as exc:
        assert "excerpt" in str(exc).lower()
    else:
        raise AssertionError("blank excerpt was accepted")
