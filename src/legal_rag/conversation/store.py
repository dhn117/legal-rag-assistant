from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from legal_rag.conversation.config import ConversationSettings
from legal_rag.conversation.models import (
    ConversationContext,
    ConversationTurn,
    new_conversation_id,
    new_turn_id,
    utc_now_iso,
)


class SQLiteConversationStore:
    """SQLite 会话存储。"""

    def __init__(
        self,
        db_path: Path,
    ) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @classmethod
    def from_settings(
        cls,
        settings: ConversationSettings | None = None,
    ) -> SQLiteConversationStore:
        if settings is None:
            settings = ConversationSettings()

        return cls(settings.store_path)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    turn_id TEXT NOT NULL UNIQUE,
                    user_query TEXT NOT NULL,
                    standalone_query TEXT NOT NULL,
                    retrieval_query TEXT,
                    route_type TEXT,
                    status TEXT,
                    final_answer TEXT,
                    used_citations_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    FOREIGN KEY(conversation_id)
                        REFERENCES conversations(conversation_id)
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_conversation_turns_conversation_id
                ON conversation_turns(conversation_id, id)
                """
            )

            connection.commit()

    def create_conversation(
        self,
        conversation_id: str | None = None,
    ) -> str:
        if conversation_id is None:
            conversation_id = new_conversation_id()

        now = utc_now_iso()

        with self.connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO conversations (
                    conversation_id,
                    created_at_utc,
                    updated_at_utc
                )
                VALUES (?, ?, ?)
                """,
                (
                    conversation_id,
                    now,
                    now,
                ),
            )

            connection.commit()

        return conversation_id

    def ensure_conversation(
        self,
        conversation_id: str,
    ) -> None:
        self.create_conversation(conversation_id)

    def add_turn(
        self,
        *,
        conversation_id: str,
        user_query: str,
        standalone_query: str,
        retrieval_query: str | None = None,
        route_type: str | None = None,
        status: str | None = None,
        final_answer: str | None = None,
        used_citations: tuple[str, ...] = (),
        metadata: dict[str, object] | None = None,
        turn_id: str | None = None,
    ) -> ConversationTurn:
        self.ensure_conversation(conversation_id)

        if turn_id is None:
            turn_id = new_turn_id()

        created_at_utc = utc_now_iso()

        if metadata is None:
            metadata = {}

        turn = ConversationTurn(
            conversation_id=conversation_id,
            turn_id=turn_id,
            user_query=user_query,
            standalone_query=standalone_query,
            retrieval_query=retrieval_query,
            route_type=route_type,
            status=status,
            final_answer=final_answer,
            used_citations=used_citations,
            created_at_utc=created_at_utc,
            metadata=dict(metadata),
        )

        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO conversation_turns (
                    conversation_id,
                    turn_id,
                    user_query,
                    standalone_query,
                    retrieval_query,
                    route_type,
                    status,
                    final_answer,
                    used_citations_json,
                    metadata_json,
                    created_at_utc
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    turn.conversation_id,
                    turn.turn_id,
                    turn.user_query,
                    turn.standalone_query,
                    turn.retrieval_query,
                    turn.route_type,
                    turn.status,
                    turn.final_answer,
                    json.dumps(
                        list(turn.used_citations),
                        ensure_ascii=False,
                    ),
                    json.dumps(
                        turn.metadata,
                        ensure_ascii=False,
                    ),
                    turn.created_at_utc,
                ),
            )

            connection.execute(
                """
                UPDATE conversations
                SET updated_at_utc = ?
                WHERE conversation_id = ?
                """,
                (
                    created_at_utc,
                    conversation_id,
                ),
            )

            connection.commit()

        return turn

    def get_recent_turns(
        self,
        *,
        conversation_id: str,
        limit: int,
    ) -> tuple[ConversationTurn, ...]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM conversation_turns
                WHERE conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (
                    conversation_id,
                    limit,
                ),
            ).fetchall()

        turns = [ConversationTurn.from_row(row) for row in rows]
        turns.reverse()

        return tuple(turns)

    def get_context(
        self,
        *,
        conversation_id: str,
        max_turns: int,
    ) -> ConversationContext:
        return ConversationContext(
            conversation_id=conversation_id,
            recent_turns=self.get_recent_turns(
                conversation_id=conversation_id,
                limit=max_turns,
            ),
        )

    def count_turns(
        self,
        *,
        conversation_id: str,
    ) -> int:
        with self.connect() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS count
                FROM conversation_turns
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()

        return int(row["count"])
