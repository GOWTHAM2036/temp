from app.memory.store import ConversationMemory
from app.rag.answering import GroundedAnswerPolicy


def test_memory_rolls_old_turns_into_summary() -> None:
    memory = ConversationMemory(max_recent_turns=2)
    memory.add_turn("s1", "user", "first")
    memory.add_turn("s1", "assistant", "second")
    memory.add_turn("s1", "user", "third")

    context = memory.context("s1")

    assert "first" in context.summary
    assert [turn.content for turn in context.recent_turns] == ["second", "third"]


def test_grounded_policy_falls_back_without_context() -> None:
    policy = GroundedAnswerPolicy()

    response = policy.fallback("What is the policy?")

    assert response.confidence == 0.0
    assert "uploaded documents" in response.answer.lower()
    assert response.citations == []
