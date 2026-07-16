from __future__ import annotations

import os
from typing import Any

# 必须位于 torch、transformers、
# sentence_transformers 和
# langchain_huggingface 导入之前。
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# 模型已经固化到本地目录。
# 运行阶段禁止尝试联网加载模型。
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from langchain_core.embeddings import (
    Embeddings,
)
from langchain_huggingface import (
    HuggingFaceEmbeddings,
)

from legal_rag.embeddings.config import (
    EmbeddingSettings,
)


def build_embedding_model(
    settings: EmbeddingSettings | None = None,
) -> Embeddings:
    """构建符合 LangChain 接口的本地 BGE-M3。"""

    resolved = settings if settings is not None else EmbeddingSettings()

    resolved.validate_model_directory()

    model_kwargs: dict[str, Any] = {
        "device": resolved.device,
        "local_files_only": (resolved.local_files_only),
        "trust_remote_code": False,
    }

    document_encode_kwargs: dict[
        str,
        Any,
    ] = {
        "batch_size": resolved.batch_size,
        "normalize_embeddings": (resolved.normalize_embeddings),
    }

    query_encode_kwargs: dict[
        str,
        Any,
    ] = {
        "batch_size": 1,
        "normalize_embeddings": (resolved.normalize_embeddings),
    }

    return HuggingFaceEmbeddings(
        model_name=str(resolved.model_path),
        model_kwargs=model_kwargs,
        encode_kwargs=(document_encode_kwargs),
        query_encode_kwargs=(query_encode_kwargs),
        show_progress=(resolved.show_progress),
        multi_process=False,
    )
