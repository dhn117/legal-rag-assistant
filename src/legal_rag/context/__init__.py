"""法律 RAG 上下文包构建模块。"""

from legal_rag.context.pack import (
    ContextEvidence,
    ContextPack,
    ContextPackError,
    ContextPackSettings,
    build_context_pack,
    document_to_context_evidence,
    truncate_text,
)

__all__ = [
    "ContextEvidence",
    "ContextPack",
    "ContextPackError",
    "ContextPackSettings",
    "build_context_pack",
    "document_to_context_evidence",
    "truncate_text",
]
