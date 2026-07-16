from __future__ import annotations

from pydantic import field_validator
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)

from legal_rag.core.config import PROJECT_ROOT


class AnswerSettings(BaseSettings):
    """RAG 最终回答生成配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="ANSWER_",
        env_ignore_empty=True,
        extra="ignore",
    )

    max_new_tokens: int = 512

    require_citation: bool = True

    auto_append_fallback_citation: bool = True

    include_context_scores: bool = False

    @field_validator("max_new_tokens")
    @classmethod
    def validate_max_new_tokens(
        cls,
        value: int,
    ) -> int:
        if value <= 0:
            raise ValueError("ANSWER_MAX_NEW_TOKENS 必须大于 0")

        return value
