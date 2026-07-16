from __future__ import annotations

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)

from legal_rag.core.config import PROJECT_ROOT


class RerankerSettings(BaseSettings):
    """Cross-Encoder reranker 配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="RERANKER_",
        env_ignore_empty=True,
        extra="ignore",
    )

    model_source: str = "AI-ModelScope/bge-reranker-v2-m3"

    model_path: Path = Path("/mnt/disk1/dhn/models/bge-reranker-v2-m3")

    physical_gpu_id: str = "2"

    device: str = "cuda:0"

    batch_size: int = 8

    max_length: int = 512

    final_top_k: int = 5

    local_files_only: bool = True

    @field_validator("model_source")
    @classmethod
    def validate_model_source(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("RERANKER_MODEL_SOURCE 不能为空")

        return normalized

    @field_validator("model_path")
    @classmethod
    def validate_model_path(
        cls,
        value: Path,
    ) -> Path:
        return value.expanduser()

    @field_validator("physical_gpu_id")
    @classmethod
    def validate_physical_gpu_id(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("RERANKER_PHYSICAL_GPU_ID 不能为空")

        return normalized

    @field_validator("device")
    @classmethod
    def validate_device(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("RERANKER_DEVICE 不能为空")

        return normalized

    @field_validator(
        "batch_size",
        "max_length",
        "final_top_k",
    )
    @classmethod
    def validate_positive_int(
        cls,
        value: int,
    ) -> int:
        if value <= 0:
            raise ValueError("reranker 数值配置必须大于 0")

        return value
