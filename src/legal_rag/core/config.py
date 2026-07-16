from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """项目统一配置。

    后续所有路径、模型名称、索引名称和运行参数，
    都必须从该对象读取，禁止在业务代码中重复硬编码。
    """

    app_name: str = "legal-rag-assistant"
    app_env: Literal["dev", "test", "prod"] = "dev"

    data_dir: Path = Path("./data")
    raw_dataset_path: Path = Path("./data/raw/laws.json")
    report_dir: Path = Path("./data/reports")
    model_dir: Path = Path("./models")
    log_dir: Path = Path("./logs")

    qwen_model_path: Path = Path("/mnt/disk1/dhn/models/Qwen2.5-7B-Instruct")
    physical_gpu_id: int = 2

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @field_validator(
        "data_dir",
        "raw_dataset_path",
        "report_dir",
        "model_dir",
        "log_dir",
        "qwen_model_path",
        mode="before",
    )
    @classmethod
    def resolve_path(cls, value: str | Path) -> Path:
        path = Path(value).expanduser()

        if path.is_absolute():
            return path.resolve()

        return (PROJECT_ROOT / path).resolve()

    @field_validator("physical_gpu_id")
    @classmethod
    def validate_gpu_id(cls, value: int) -> int:
        if value < 0:
            raise ValueError("PHYSICAL_GPU_ID 不能小于 0")
        return value

    def ensure_runtime_directories(self) -> None:
        directories = [
            self.data_dir,
            self.data_dir / "raw",
            self.data_dir / "interim",
            self.data_dir / "processed",
            self.data_dir / "evaluation",
            self.report_dir,
            self.model_dir,
            self.log_dir,
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_runtime_directories()
    return settings
