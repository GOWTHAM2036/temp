from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal


@dataclass(frozen=True)
class ConversationTurn:
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(frozen=True)
class MemoryContext:
    summary: str
    recent_turns: list[ConversationTurn]
    long_term: dict[str, str]


class ConversationMemory:
    def __init__(self, max_recent_turns: int = 8) -> None:
        if max_recent_turns < 1:
            raise ValueError("max_recent_turns must be at least 1")
        self.max_recent_turns = max_recent_turns
        self._turns: dict[str, list[ConversationTurn]] = {}
        self._summaries: dict[str, str] = {}
        self._long_term: dict[str, dict[str, str]] = {}

    def add_turn(self, session_id: str, role: Literal["user", "assistant"], content: str) -> None:
        if not content.strip():
            raise ValueError("content must not be blank")
        turns = self._turns.setdefault(session_id, [])
        turns.append(ConversationTurn(role=role, content=content.strip()))
        self._compact(session_id)

    def remember(self, session_id: str, key: str, value: str) -> None:
        self._long_term.setdefault(session_id, {})[key] = value

    def context(self, session_id: str) -> MemoryContext:
        return MemoryContext(
            summary=self._summaries.get(session_id, ""),
            recent_turns=list(self._turns.get(session_id, [])),
            long_term=dict(self._long_term.get(session_id, {})),
        )

    def _compact(self, session_id: str) -> None:
        turns = self._turns.get(session_id, [])
        if len(turns) <= self.max_recent_turns:
            return
        overflow = turns[: -self.max_recent_turns]
        self._turns[session_id] = turns[-self.max_recent_turns :]
        existing = self._summaries.get(session_id, "")
        addition = " ".join(f"{turn.role}: {turn.content}" for turn in overflow)
        self._summaries[session_id] = f"{existing} {addition}".strip()
