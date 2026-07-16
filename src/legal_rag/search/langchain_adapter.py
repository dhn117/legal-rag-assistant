from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import (
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

from legal_rag.search.retriever import (
    FusedSearchHit,
    LegalSearchFilters,
)

SOURCE_METADATA_KEYS = (
    "chunk_id",
    "document_id",
    "source_record_id",
    "dataset_partition",
    "jurisdiction_level",
    "region_name",
    "law_type",
    "status",
    "document_form",
    "chunk_type",
    "title",
    "canonical_title",
    "office",
    "chapter_title",
    "section_title",
    "article_heading",
    "article_number",
    "article_order",
    "publish_date",
    "effective_date_candidate",
    "source_url",
)


def _metadata_value(
    value: Any,
) -> Any:
    if value is None:
        return None

    if isinstance(
        value,
        str | int | float | bool,
    ):
        return value

    if isinstance(value, list):
        cleaned_items = [_metadata_value(item) for item in value]

        return [item for item in cleaned_items if item is not None]

    if isinstance(value, tuple):
        return [_metadata_value(item) for item in value]

    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}

        for key, item in value.items():
            cleaned_value = _metadata_value(item)

            if cleaned_value is not None:
                cleaned[str(key)] = cleaned_value

        return cleaned

    return str(value)


def fused_hit_to_document(
    hit: FusedSearchHit,
) -> Document:
    """把融合检索命中转换为 LangChain Document。"""

    source = hit.source

    page_content = str(
        source.get("retrieval_text")
        or source.get("content")
        or source.get("article_heading")
        or source.get("title")
        or ""
    ).strip()

    if not page_content:
        page_content = f"{hit.chunk_id}\n{hit.document_id}"

    metadata: dict[str, Any] = {}

    for key in SOURCE_METADATA_KEYS:
        value = _metadata_value(source.get(key))

        if value is not None:
            metadata[key] = value

    source_metadata = source.get("metadata")

    if isinstance(source_metadata, dict):
        metadata["source_metadata"] = _metadata_value(source_metadata)

    metadata.update(
        {
            "retrieval_fused_score": hit.fused_score,
            "retrieval_bm25_rank": hit.bm25_rank,
            "retrieval_vector_rank": hit.vector_rank,
            "retrieval_bm25_score": hit.bm25_score,
            "retrieval_vector_score": hit.vector_score,
            "retrieval_channels": list(hit.channels),
        }
    )

    return Document(
        page_content=page_content,
        metadata=metadata,
    )


def fused_hits_to_documents(
    hits: Sequence[FusedSearchHit],
) -> list[Document]:
    """批量转换融合检索命中。"""

    return [fused_hit_to_document(hit) for hit in hits]


class LegalHybridLangChainRetriever(BaseRetriever):
    """LangChain 标准法律混合检索器。

    该类输出 list[Document]，后续可以直接接入
    reranker、prompt template 或生成链路。
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    hybrid_retriever: Any

    embedding_model: Any

    filters: LegalSearchFilters = Field(default_factory=LegalSearchFilters)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        _ = run_manager

        query_vector = self.embedding_model.embed_query(query)

        result = self.hybrid_retriever.hybrid_search(
            query=query,
            query_vector=query_vector,
            filters=self.filters,
        )

        return fused_hits_to_documents(result.fused_hits)
