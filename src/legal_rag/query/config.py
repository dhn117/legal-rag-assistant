from __future__ import annotations

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from legal_rag.core.config import PROJECT_ROOT


class QueryProcessingSettings(BaseSettings):
    """查询改写与法律意图路由配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="QUERY_PROCESSING_",
        env_ignore_empty=True,
        extra="ignore",
    )

    enable_rewrite: bool = True
    max_query_chars: int = 300
    default_partition: str = "current_core"
    default_status: str = "effective"

    @field_validator("max_query_chars")
    @classmethod
    def validate_max_query_chars(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("QUERY_PROCESSING_MAX_QUERY_CHARS 必须大于 0")
        return value

    @field_validator("default_partition", "default_status")
    @classmethod
    def validate_non_empty_string(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("查询处理默认配置不能为空")
        return normalized
