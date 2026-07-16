"""法律 RAG 本地生成模型模块。"""

from legal_rag.generation.config import (
    GeneratorSettings,
)
from legal_rag.generation.service import (
    ChatMessage,
    GenerationResult,
    GeneratorArtifactReport,
    GeneratorModelArtifactError,
    GeneratorRuntimeError,
    LocalQwenGenerator,
    build_default_chat_messages,
    build_default_generator,
    build_local_qwen_generator,
    configure_generator_runtime,
    resolve_torch_dtype,
    validate_generator_model_artifacts,
)

__all__ = [
    "ChatMessage",
    "GenerationResult",
    "GeneratorArtifactReport",
    "GeneratorModelArtifactError",
    "GeneratorRuntimeError",
    "GeneratorSettings",
    "LocalQwenGenerator",
    "build_default_chat_messages",
    "build_default_generator",
    "build_local_qwen_generator",
    "configure_generator_runtime",
    "resolve_torch_dtype",
    "validate_generator_model_artifacts",
]
