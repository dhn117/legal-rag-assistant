from pathlib import Path

import pytest

from legal_rag.generation import (
    GeneratorSettings,
    build_default_chat_messages,
    resolve_torch_dtype,
    validate_generator_model_artifacts,
)
from legal_rag.generation.service import (
    GeneratorRuntimeError,
)


class FakeTorch:
    float16 = "float16"
    bfloat16 = "bfloat16"
    float32 = "float32"


def test_validate_generator_model_artifacts(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "qwen"
    model_path.mkdir()

    (model_path / "config.json").write_text(
        "{}",
        encoding="utf-8",
    )

    (model_path / "model.safetensors").write_bytes(b"test")

    (model_path / "tokenizer.json").write_text(
        "{}",
        encoding="utf-8",
    )

    settings = GeneratorSettings(model_path=model_path)

    report = validate_generator_model_artifacts(settings)

    assert report.passed is True
    assert report.config_exists is True
    assert report.weight_files == ("model.safetensors",)
    assert report.tokenizer_files == ("tokenizer.json",)


def test_resolve_torch_dtype() -> None:
    assert (
        resolve_torch_dtype(
            FakeTorch(),
            "float16",
        )
        == "float16"
    )

    assert (
        resolve_torch_dtype(
            FakeTorch(),
            "bfloat16",
        )
        == "bfloat16"
    )

    assert (
        resolve_torch_dtype(
            FakeTorch(),
            "float32",
        )
        == "float32"
    )

    assert (
        resolve_torch_dtype(
            FakeTorch(),
            "auto",
        )
        == "auto"
    )


def test_resolve_torch_dtype_rejects_unknown() -> None:
    with pytest.raises(
        GeneratorRuntimeError,
        match="不支持的 torch dtype",
    ):
        resolve_torch_dtype(
            FakeTorch(),
            "bad-dtype",
        )


def test_build_default_chat_messages() -> None:
    messages = build_default_chat_messages("测试问题")

    assert len(messages) == 2
    assert messages[0].role == "system"
    assert messages[1].role == "user"
    assert messages[1].content == "测试问题"
