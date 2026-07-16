from __future__ import annotations

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from legal_rag.core.config import PROJECT_ROOT


class ConversationSettings(BaseSettings):
    """多轮对话会话记忆配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="CONVERSATION_",
        env_ignore_empty=True,
        extra="ignore",
    )

    enable: bool = True
    store_path: Path = PROJECT_ROOT / "data/conversations/conversations.sqlite3"
    max_history_turns: int = 6
    max_query_chars: int = 300
    enable_followup_rewrite: bool = True

    @field_validator("store_path", mode="before")
    @classmethod
    def resolve_store_path(cls, value: object) -> Path:
        path = Path(str(value)).expanduser()

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        return path.resolve()

    @field_validator("max_history_turns")
    @classmethod
    def validate_max_history_turns(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("CONVERSATION_MAX_HISTORY_TURNS 必须大于 0")

        return value

    @field_validator("max_query_chars")
    @classmethod
    def validate_max_query_chars(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("CONVERSATION_MAX_QUERY_CHARS 必须大于 0")

        return value
