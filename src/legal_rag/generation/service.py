from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from legal_rag.generation.config import (
    GeneratorSettings,
)


class GeneratorModelArtifactError(RuntimeError):
    """生成模型本地文件不完整。"""


class GeneratorRuntimeError(RuntimeError):
    """生成模型推理失败。"""


@dataclass(frozen=True, slots=True)
class GeneratorArtifactReport:
    """本地 Qwen 模型文件检查结果。"""

    model_source: str
    model_path: Path
    config_exists: bool
    weight_files: tuple[str, ...]
    tokenizer_files: tuple[str, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_source": self.model_source,
            "model_path": str(self.model_path),
            "config_exists": self.config_exists,
            "weight_files": list(self.weight_files),
            "tokenizer_files": list(self.tokenizer_files),
            "passed": self.passed,
        }


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """生成模型输入消息。"""

    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {
            "role": self.role,
            "content": self.content,
        }


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """生成结果。"""

    prompt: str
    text: str
    input_token_count: int | None
    output_token_count: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "text": self.text,
            "input_token_count": self.input_token_count,
            "output_token_count": self.output_token_count,
        }


def _find_weight_files(
    model_path: Path,
) -> tuple[str, ...]:
    names: set[str] = set()

    for name in [
        "model.safetensors",
        "pytorch_model.bin",
    ]:
        if (model_path / name).is_file():
            names.add(name)

    for pattern in [
        "model-*.safetensors",
        "pytorch_model-*.bin",
        "*.safetensors",
        "*.bin",
    ]:
        for path in model_path.glob(pattern):
            if path.is_file():
                names.add(path.name)

    return tuple(sorted(names))


def _find_tokenizer_files(
    model_path: Path,
) -> tuple[str, ...]:
    candidates = [
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "sentencepiece.bpe.model",
        "spiece.model",
        "vocab.txt",
        "special_tokens_map.json",
    ]

    return tuple(name for name in candidates if (model_path / name).is_file())


def validate_generator_model_artifacts(
    settings: GeneratorSettings,
) -> GeneratorArtifactReport:
    """检查本地 Qwen 模型目录。"""

    model_path = settings.model_path

    if not model_path.is_dir():
        raise GeneratorModelArtifactError(f"生成模型目录不存在：{model_path}")

    config_exists = (model_path / "config.json").is_file()

    weight_files = _find_weight_files(model_path)

    tokenizer_files = _find_tokenizer_files(model_path)

    passed = config_exists and bool(weight_files) and bool(tokenizer_files)

    report = GeneratorArtifactReport(
        model_source=settings.model_source,
        model_path=model_path,
        config_exists=config_exists,
        weight_files=weight_files,
        tokenizer_files=tokenizer_files,
        passed=passed,
    )

    if not passed:
        raise GeneratorModelArtifactError(f"生成模型文件不完整：{report.to_dict()}")

    return report


def configure_generator_runtime(
    settings: GeneratorSettings,
) -> None:
    """设置生成模型使用的物理 GPU。"""

    os.environ["CUDA_VISIBLE_DEVICES"] = settings.physical_gpu_id


def resolve_torch_dtype(
    torch_module: Any,
    dtype_name: str,
) -> Any:
    """把配置中的 dtype 名称转换为 torch dtype。"""

    normalized = dtype_name.strip().lower()

    if normalized == "auto":
        return "auto"

    if normalized == "float16":
        return torch_module.float16

    if normalized == "bfloat16":
        return torch_module.bfloat16

    if normalized == "float32":
        return torch_module.float32

    raise GeneratorRuntimeError(f"不支持的 torch dtype：{dtype_name}")


def build_default_chat_messages(
    user_prompt: str,
) -> list[ChatMessage]:
    """构造基础 smoke test 消息。"""

    return [
        ChatMessage(
            role="system",
            content=("你是一个中文法律智能问答系统的本地生成模型。请严格、简洁地回答。"),
        ),
        ChatMessage(
            role="user",
            content=user_prompt,
        ),
    ]


@dataclass(slots=True)
class LocalQwenGenerator:
    """本地 Qwen 生成服务。"""

    model: Any
    tokenizer: Any
    settings: GeneratorSettings
    torch_module: Any

    def _build_prompt(
        self,
        messages: list[ChatMessage],
    ) -> str:
        message_dicts = [message.to_dict() for message in messages]

        if hasattr(
            self.tokenizer,
            "apply_chat_template",
        ):
            return str(
                self.tokenizer.apply_chat_template(
                    message_dicts,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        lines: list[str] = []

        for message in messages:
            lines.append(f"{message.role}: {message.content}")

        lines.append("assistant:")

        return "\n".join(lines)

    def generate(
        self,
        messages: list[ChatMessage],
        *,
        max_new_tokens: int | None = None,
    ) -> GenerationResult:
        if not messages:
            raise GeneratorRuntimeError("messages 不能为空")

        prompt = self._build_prompt(messages)

        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
        )

        encoded_on_device = {key: value.to(self.settings.device) for key, value in encoded.items()}

        input_ids = encoded_on_device["input_ids"]

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": (
                max_new_tokens if max_new_tokens is not None else self.settings.max_new_tokens
            ),
            "do_sample": self.settings.do_sample,
            "eos_token_id": getattr(
                self.tokenizer,
                "eos_token_id",
                None,
            ),
            "pad_token_id": getattr(
                self.tokenizer,
                "eos_token_id",
                None,
            ),
        }

        if self.settings.do_sample:
            generation_kwargs.update(
                {
                    "temperature": self.settings.temperature,
                    "top_p": self.settings.top_p,
                }
            )

        with self.torch_module.no_grad():
            output_ids = self.model.generate(
                **encoded_on_device,
                **generation_kwargs,
            )

        generated_ids = output_ids[
            0,
            input_ids.shape[-1] :,
        ]

        text = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

        output_token_count = int(generated_ids.shape[-1])

        input_token_count = int(input_ids.shape[-1])

        if not text:
            raise GeneratorRuntimeError("模型生成结果为空")

        return GenerationResult(
            prompt=prompt,
            text=text,
            input_token_count=input_token_count,
            output_token_count=output_token_count,
        )


def build_local_qwen_generator(
    settings: GeneratorSettings | None = None,
) -> LocalQwenGenerator:
    """从本地目录加载 Qwen。"""

    resolved = settings if settings is not None else GeneratorSettings()

    validate_generator_model_artifacts(resolved)

    configure_generator_runtime(resolved)

    torch_module = importlib.import_module("torch")

    transformers_module = importlib.import_module("transformers")

    tokenizer_class = transformers_module.AutoTokenizer

    model_class = transformers_module.AutoModelForCausalLM

    torch_dtype = resolve_torch_dtype(
        torch_module,
        resolved.torch_dtype,
    )

    tokenizer = tokenizer_class.from_pretrained(
        str(resolved.model_path),
        local_files_only=resolved.local_files_only,
        trust_remote_code=resolved.trust_remote_code,
    )

    model = model_class.from_pretrained(
        str(resolved.model_path),
        torch_dtype=torch_dtype,
        local_files_only=resolved.local_files_only,
        trust_remote_code=resolved.trust_remote_code,
    )

    model.to(resolved.device)
    model.eval()

    return LocalQwenGenerator(
        model=model,
        tokenizer=tokenizer,
        settings=resolved,
        torch_module=torch_module,
    )


def build_default_generator(
    settings: GeneratorSettings | None = None,
) -> LocalQwenGenerator:
    return build_local_qwen_generator(settings)
