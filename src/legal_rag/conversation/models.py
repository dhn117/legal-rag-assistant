from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def new_conversation_id() -> str:
    return f"conv_{uuid4().hex}"


def new_turn_id() -> str:
    return f"turn_{uuid4().hex}"


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    conversation_id: str
    turn_id: str
    user_query: str
    standalone_query: str
    retrieval_query: str | None = None
    route_type: str | None = None
    status: str | None = None
    final_answer: str | None = None
    used_citations: tuple[str, ...] = ()
    created_at_utc: str = field(default_factory=utc_now_iso)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "turn_id": self.turn_id,
            "user_query": self.user_query,
            "standalone_query": self.standalone_query,
            "retrieval_query": self.retrieval_query,
            "route_type": self.route_type,
            "status": self.status,
            "final_answer": self.final_answer,
            "used_citations": list(self.used_citations),
            "created_at_utc": self.created_at_utc,
            "metadata": self.metadata,
        }

    @classmethod
    def from_row(cls, row: Any) -> ConversationTurn:
        used_citations_raw = row["used_citations_json"] or "[]"
        metadata_raw = row["metadata_json"] or "{}"

        used_citations_payload = json.loads(used_citations_raw)
        metadata_payload = json.loads(metadata_raw)

        if not isinstance(used_citations_payload, list):
            used_citations_payload = []

        if not isinstance(metadata_payload, dict):
            metadata_payload = {}

        return cls(
            conversation_id=str(row["conversation_id"]),
            turn_id=str(row["turn_id"]),
            user_query=str(row["user_query"]),
            standalone_query=str(row["standalone_query"]),
            retrieval_query=row["retrieval_query"],
            route_type=row["route_type"],
            status=row["status"],
            final_answer=row["final_answer"],
            used_citations=tuple(str(item) for item in used_citations_payload),
            created_at_utc=str(row["created_at_utc"]),
            metadata=metadata_payload,
        )


@dataclass(frozen=True, slots=True)
class ConversationContext:
    conversation_id: str
    recent_turns: tuple[ConversationTurn, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "conversation_id": self.conversation_id,
            "recent_turns": [turn.to_dict() for turn in self.recent_turns],
        }

    @property
    def has_history(self) -> bool:
        return bool(self.recent_turns)

    @property
    def latest_turn(self) -> ConversationTurn | None:
        if not self.recent_turns:
            return None

        return self.recent_turns[-1]


@dataclass(frozen=True, slots=True)
class ConversationRewriteResult:
    original_query: str
    standalone_query: str
    used_history: bool
    reason: str
    source_turn_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_query": self.original_query,
            "standalone_query": self.standalone_query,
            "used_history": self.used_history,
            "reason": self.reason,
            "source_turn_ids": list(self.source_turn_ids),
        }
