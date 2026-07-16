from __future__ import annotations

from pydantic import field_validator
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)

from legal_rag.core.config import PROJECT_ROOT


class ApiSettings(BaseSettings):
    """FastAPI 服务工程化配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="API_",
        env_ignore_empty=True,
        extra="ignore",
    )

    request_timeout_seconds: int = 900
    log_level: str = "INFO"
    warmup_on_startup: bool = True
    warmup_reranker: bool = False
    warmup_generator: bool = False
    environment: str = "dev"
    service_name: str = "legal-rag-assistant"

    @field_validator("request_timeout_seconds")
    @classmethod
    def validate_request_timeout_seconds(
        cls,
        value: int,
    ) -> int:
        if value <= 0:
            raise ValueError("API_REQUEST_TIMEOUT_SECONDS 必须大于 0")

        return value

    @field_validator("log_level")
    @classmethod
    def validate_log_level(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip().upper()

        allowed = {
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
        }

        if normalized not in allowed:
            raise ValueError("API_LOG_LEVEL 必须是 DEBUG/INFO/WARNING/ERROR/CRITICAL")

        return normalized

    @field_validator("environment", "service_name")
    @classmethod
    def validate_non_empty_string(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("API 字符串配置不能为空")

        return normalized
