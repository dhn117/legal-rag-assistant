from __future__ import annotations

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)

from legal_rag.core.config import PROJECT_ROOT


class GeneratorSettings(BaseSettings):
    """本地 Qwen 生成模型配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="GENERATOR_",
        env_ignore_empty=True,
        extra="ignore",
    )

    model_source: str = "Qwen/Qwen2.5-7B-Instruct"

    model_path: Path = Path("/mnt/disk1/dhn/models/Qwen2.5-7B-Instruct")

    physical_gpu_id: str = "2"

    device: str = "cuda:0"

    torch_dtype: str = "float16"

    max_new_tokens: int = 256

    temperature: float = 0.1

    top_p: float = 0.9

    do_sample: bool = False

    local_files_only: bool = True

    trust_remote_code: bool = False

    @field_validator("model_source")
    @classmethod
    def validate_model_source(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("GENERATOR_MODEL_SOURCE 不能为空")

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
            raise ValueError("GENERATOR_PHYSICAL_GPU_ID 不能为空")

        return normalized

    @field_validator("device")
    @classmethod
    def validate_device(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("GENERATOR_DEVICE 不能为空")

        return normalized

    @field_validator("torch_dtype")
    @classmethod
    def validate_torch_dtype(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip().lower()

        allowed = {
            "auto",
            "float16",
            "bfloat16",
            "float32",
        }

        if normalized not in allowed:
            raise ValueError("GENERATOR_TORCH_DTYPE 必须是 auto/float16/bfloat16/float32")

        return normalized

    @field_validator("max_new_tokens")
    @classmethod
    def validate_max_new_tokens(
        cls,
        value: int,
    ) -> int:
        if value <= 0:
            raise ValueError("GENERATOR_MAX_NEW_TOKENS 必须大于 0")

        return value

    @field_validator("temperature")
    @classmethod
    def validate_temperature(
        cls,
        value: float,
    ) -> float:
        if value < 0:
            raise ValueError("GENERATOR_TEMPERATURE 不能小于 0")

        return value

    @field_validator("top_p")
    @classmethod
    def validate_top_p(
        cls,
        value: float,
    ) -> float:
        if value <= 0 or value > 1:
            raise ValueError("GENERATOR_TOP_P 必须在 (0, 1] 范围内")

        return value
