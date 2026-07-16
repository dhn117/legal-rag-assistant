from pathlib import Path

import pytest
from pydantic import ValidationError

from legal_rag.embeddings.config import (
    EmbeddingSettings,
)


def create_fake_model_directory(
    model_dir: Path,
) -> None:
    model_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    required_files = [
        "config.json",
        "modules.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "1_Pooling/config.json",
    ]

    for relative_path in required_files:
        path = model_dir / relative_path

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_text(
            "{}",
            encoding="utf-8",
        )

    weight_path = model_dir / "model.safetensors"

    with weight_path.open("wb") as file:
        file.truncate(101 * 1024 * 1024)


def test_embedding_settings_accept_valid_model(
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "bge-m3"

    create_fake_model_directory(model_dir)

    settings = EmbeddingSettings(
        physical_gpu_id=2,
        device="cuda:0",
        model_path=model_dir,
        batch_size=8,
    )

    settings.validate_model_directory()

    assert settings.model_path == (model_dir.resolve())

    assert settings.batch_size == 8


def test_embedding_settings_reject_other_gpu(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ValidationError,
        match="physical_gpu_id 必须是 0/1/2 之一",
    ):
        EmbeddingSettings(
            physical_gpu_id=3,
            model_path=tmp_path,
        )


def test_embedding_settings_reject_zero_batch(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ValidationError,
        match="必须大于 0",
    ):
        EmbeddingSettings(
            model_path=tmp_path,
            batch_size=0,
        )


def test_missing_model_directory_is_rejected(
    tmp_path: Path,
) -> None:
    settings = EmbeddingSettings(model_path=(tmp_path / "missing"))

    with pytest.raises(
        FileNotFoundError,
        match="模型目录不存在",
    ):
        settings.validate_model_directory()
