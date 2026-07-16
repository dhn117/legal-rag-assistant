from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)

from legal_rag.core.config import PROJECT_ROOT


class EmbeddingSettings(BaseSettings):
    """本地 BGE-M3 Embedding 配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="EMBEDDING_",
        extra="ignore",
    )

    physical_gpu_id: int = 2

    # 物理 GPU 2 经过 CUDA_VISIBLE_DEVICES=2
    # 后，在进程中表现为逻辑 cuda:0。
    device: Literal["cpu", "cuda:0"] = "cuda:0"

    model_path: Path = Path("/mnt/disk1/dhn/models/bge-m3")

    batch_size: int = 8

    normalize_embeddings: bool = True
    show_progress: bool = False
    local_files_only: bool = True

    @field_validator("physical_gpu_id")
    @classmethod
    def validate_physical_gpu_id(
        cls,
        value: int,
    ) -> int:
        allowed = {
            0,
            1,
            2,
        }

        if value not in allowed:
            raise ValueError("physical_gpu_id 必须是 0/1/2 之一")

        return value

    @field_validator(
        "model_path",
        mode="before",
    )
    @classmethod
    def resolve_model_path(
        cls,
        value: object,
    ) -> Path:
        path = Path(str(value)).expanduser()

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        return path.resolve()

    @field_validator("batch_size")
    @classmethod
    def validate_batch_size(
        cls,
        value: int,
    ) -> int:
        if value <= 0:
            raise ValueError("EMBEDDING_BATCH_SIZE 必须大于 0")

        return value

    def find_weight_files(
        self,
    ) -> list[Path]:
        """查找单文件或分片形式的模型权重。"""

        weight_files = [
            *self.model_path.glob("*.safetensors"),
            *self.model_path.glob("pytorch_model*.bin"),
        ]

        return sorted(set(weight_files))

    def validate_model_directory(
        self,
    ) -> None:
        """验证本地 Sentence Transformers 模型目录。"""

        if not self.model_path.exists():
            raise FileNotFoundError(f"BGE-M3 模型目录不存在：{self.model_path}")

        if not self.model_path.is_dir():
            raise ValueError(f"BGE-M3 模型路径不是目录：{self.model_path}")

        required_files = [
            "config.json",
            "modules.json",
            "tokenizer_config.json",
            "1_Pooling/config.json",
        ]

        missing_files = [
            relative_path
            for relative_path in required_files
            if not (self.model_path / relative_path).is_file()
        ]

        tokenizer_candidates = [
            self.model_path / "tokenizer.json",
            self.model_path / "sentencepiece.bpe.model",
        ]

        if not any(path.is_file() for path in tokenizer_candidates):
            missing_files.append("tokenizer.json 或 sentencepiece.bpe.model")

        weight_files = self.find_weight_files()

        if not weight_files:
            missing_files.append("*.safetensors 或 pytorch_model*.bin")

        if missing_files:
            raise FileNotFoundError("BGE-M3 模型目录缺少文件：" + ", ".join(missing_files))

        for weight_file in weight_files:
            if weight_file.stat().st_size <= 100 * 1024 * 1024:
                raise ValueError(f"模型权重文件过小，可能下载不完整：{weight_file}")
