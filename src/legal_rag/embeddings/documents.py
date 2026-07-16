from __future__ import annotations

import hashlib
from typing import Any

from langchain_core.documents import (
    Document,
)


class ChunkDocumentError(ValueError):
    """Chunk 无法转换成 LangChain Document。"""


DOCUMENT_METADATA_FIELDS = (
    "chunk_id",
    "document_id",
    "source_id",
    "source_index",
    "title",
    "canonical_title",
    "authority",
    "document_type",
    "document_form",
    "status",
    "status_raw",
    "publication_date",
    "effective_date_candidate",
    "jurisdiction_level",
    "region_name",
    "province_name",
    "region_level",
    "version_group_id",
    "is_latest_effective_in_group",
    "dataset_partition",
    "parser_route",
    "segment_type",
    "segment_index",
    "part_index",
    "chunk_index_in_document",
    "part",
    "chapter",
    "section",
    "article_number",
    "decision_item_number",
    "content_char_count",
    "content_hash",
    "source_url",
)


def sha256_text(
    value: str,
) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def chunk_to_document(
    chunk: dict[str, Any],
) -> Document:
    """将项目 Chunk 转换成 LangChain Document。

    page_content 使用 retrieval_text，而不是仅使用正文，
    因为 retrieval_text 已经包含：

    标题
    文件类型
    制定机关
    效力状态
    地区
    编章节条结构
    正文
    """

    chunk_id = str(
        chunk.get(
            "chunk_id",
            "",
        )
    ).strip()

    document_id = str(
        chunk.get(
            "document_id",
            "",
        )
    ).strip()

    retrieval_text = str(
        chunk.get(
            "retrieval_text",
            "",
        )
    ).strip()

    content_hash = str(
        chunk.get(
            "content_hash",
            "",
        )
    ).strip()

    if not chunk_id:
        raise ChunkDocumentError("Chunk 缺少 chunk_id")

    if not document_id:
        raise ChunkDocumentError(f"Chunk {chunk_id} 缺少 document_id")

    if not retrieval_text:
        raise ChunkDocumentError(f"Chunk {chunk_id} 缺少 retrieval_text")

    if not content_hash:
        raise ChunkDocumentError(f"Chunk {chunk_id} 缺少 content_hash")

    metadata = {field: chunk.get(field) for field in DOCUMENT_METADATA_FIELDS}

    metadata["retrieval_text_hash"] = sha256_text(retrieval_text)

    return Document(
        page_content=retrieval_text,
        metadata=metadata,
    )


def document_to_row_mapping(
    document: Document,
    row_index: int,
) -> dict[str, Any]:
    """生成向量行号与 Chunk 的对应关系。"""

    if row_index < 0:
        raise ValueError("row_index 不能小于 0")

    metadata = document.metadata

    chunk_id = str(
        metadata.get(
            "chunk_id",
            "",
        )
    ).strip()

    document_id = str(
        metadata.get(
            "document_id",
            "",
        )
    ).strip()

    content_hash = str(
        metadata.get(
            "content_hash",
            "",
        )
    ).strip()

    retrieval_text_hash = str(
        metadata.get(
            "retrieval_text_hash",
            "",
        )
    ).strip()

    if not all(
        [
            chunk_id,
            document_id,
            content_hash,
            retrieval_text_hash,
        ]
    ):
        raise ChunkDocumentError("Document metadata 不完整，无法建立向量行映射")

    return {
        "row_index": row_index,
        "chunk_id": chunk_id,
        "document_id": document_id,
        "content_hash": content_hash,
        "retrieval_text_hash": (retrieval_text_hash),
        "dataset_partition": (metadata.get("dataset_partition")),
        "title": metadata.get("title"),
        "article_number": (metadata.get("article_number")),
        "source_url": metadata.get("source_url"),
    }
