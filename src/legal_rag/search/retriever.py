from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from elasticsearch import Elasticsearch
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from legal_rag.core.config import PROJECT_ROOT
from legal_rag.search.config import ElasticsearchSettings
from legal_rag.search.index_admin import response_body


class RetrievalSettings(BaseSettings):
    """混合检索参数配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="RETRIEVAL_",
        env_ignore_empty=True,
        extra="ignore",
    )

    bm25_top_k: int = 30
    vector_top_k: int = 30
    vector_num_candidates: int = 100
    rrf_top_k: int = 30
    rrf_k: int = 60
    final_top_k: int = 8
    default_dataset_partition: str = "current_core"

    @field_validator(
        "bm25_top_k",
        "vector_top_k",
        "vector_num_candidates",
        "rrf_top_k",
        "rrf_k",
        "final_top_k",
    )
    @classmethod
    def validate_positive_int(
        cls,
        value: int,
    ) -> int:
        if value <= 0:
            raise ValueError("检索参数必须大于 0")

        return value

    @field_validator("default_dataset_partition")
    @classmethod
    def validate_default_partition(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if normalized not in {
            "current_core",
            "current_supplemental",
        }:
            raise ValueError("默认分区必须是 current_core 或 current_supplemental")

        return normalized


@dataclass(frozen=True, slots=True)
class LegalSearchFilters:
    """法律检索过滤条件。"""

    dataset_partitions: tuple[str, ...] = ("current_core",)
    statuses: tuple[str, ...] = ("effective",)
    jurisdiction_levels: tuple[str, ...] = ()
    law_types: tuple[str, ...] = ()
    document_forms: tuple[str, ...] = ()
    title_keywords: tuple[str, ...] = ()

    def to_elasticsearch_filters(self) -> list[dict[str, Any]]:
        filters: list[dict[str, Any]] = []

        if self.dataset_partitions:
            filters.append({"terms": {"dataset_partition": list(self.dataset_partitions)}})

        if self.statuses:
            filters.append({"terms": {"status": list(self.statuses)}})

        if self.jurisdiction_levels:
            filters.append({"terms": {"jurisdiction_level": list(self.jurisdiction_levels)}})

        if self.law_types:
            filters.append({"terms": {"law_type": list(self.law_types)}})

        if self.document_forms:
            filters.append({"terms": {"document_form": list(self.document_forms)}})

        for keyword in self.title_keywords:
            normalized = keyword.strip()

            if normalized:
                filters.append({"match": {"title": normalized}})

        return filters


@dataclass(frozen=True, slots=True)
class SearchHit:
    """单路检索命中。"""

    chunk_id: str
    document_id: str
    source: dict[str, Any]
    score: float
    rank: int
    channel: str


@dataclass(frozen=True, slots=True)
class FusedSearchHit:
    """RRF 融合后的命中。"""

    chunk_id: str
    document_id: str
    source: dict[str, Any]
    fused_score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    bm25_score: float | None = None
    vector_score: float | None = None
    channels: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True, slots=True)
class HybridSearchResult:
    """混合检索结果。"""

    query: str
    filters: LegalSearchFilters
    bm25_hits: tuple[SearchHit, ...]
    vector_hits: tuple[SearchHit, ...]
    fused_hits: tuple[FusedSearchHit, ...]


def _as_source(
    hit: dict[str, Any],
) -> dict[str, Any]:
    source = hit.get("_source", {})

    if not isinstance(source, dict):
        return {}

    return cast(dict[str, Any], source)


def _as_score(
    value: object,
) -> float:
    if isinstance(value, int | float):
        return float(value)

    return 0.0


def parse_search_hits(
    response: dict[str, Any],
    *,
    channel: str,
) -> tuple[SearchHit, ...]:
    """解析 Elasticsearch search 响应。"""

    hits_root = response.get("hits", {})

    if not isinstance(hits_root, dict):
        return ()

    raw_hits = hits_root.get("hits", [])

    if not isinstance(raw_hits, list):
        return ()

    parsed: list[SearchHit] = []

    for index, raw_hit in enumerate(raw_hits, start=1):
        if not isinstance(raw_hit, dict):
            continue

        source = _as_source(raw_hit)

        chunk_id = str(source.get("chunk_id", "")).strip()
        document_id = str(source.get("document_id", "")).strip()

        if not chunk_id or not document_id:
            continue

        parsed.append(
            SearchHit(
                chunk_id=chunk_id,
                document_id=document_id,
                source=source,
                score=_as_score(raw_hit.get("_score")),
                rank=index,
                channel=channel,
            )
        )

    return tuple(parsed)


def reciprocal_rank_fusion(
    *,
    bm25_hits: Sequence[SearchHit],
    vector_hits: Sequence[SearchHit],
    rrf_k: int,
    top_k: int,
) -> tuple[FusedSearchHit, ...]:
    """使用 Reciprocal Rank Fusion 融合 BM25 与向量结果。"""

    if rrf_k <= 0:
        raise ValueError("rrf_k 必须大于 0")

    if top_k <= 0:
        raise ValueError("top_k 必须大于 0")

    state: dict[str, dict[str, Any]] = {}

    for hit in bm25_hits:
        payload = state.setdefault(
            hit.chunk_id,
            {
                "chunk_id": hit.chunk_id,
                "document_id": hit.document_id,
                "source": hit.source,
                "fused_score": 0.0,
                "bm25_rank": None,
                "vector_rank": None,
                "bm25_score": None,
                "vector_score": None,
                "channels": set(),
            },
        )

        payload["fused_score"] += 1.0 / (rrf_k + hit.rank)
        payload["bm25_rank"] = hit.rank
        payload["bm25_score"] = hit.score
        payload["channels"].add("bm25")

    for hit in vector_hits:
        payload = state.setdefault(
            hit.chunk_id,
            {
                "chunk_id": hit.chunk_id,
                "document_id": hit.document_id,
                "source": hit.source,
                "fused_score": 0.0,
                "bm25_rank": None,
                "vector_rank": None,
                "bm25_score": None,
                "vector_score": None,
                "channels": set(),
            },
        )

        payload["fused_score"] += 1.0 / (rrf_k + hit.rank)
        payload["vector_rank"] = hit.rank
        payload["vector_score"] = hit.score
        payload["channels"].add("vector")

    fused = [
        FusedSearchHit(
            chunk_id=str(payload["chunk_id"]),
            document_id=str(payload["document_id"]),
            source=cast(dict[str, Any], payload["source"]),
            fused_score=float(payload["fused_score"]),
            bm25_rank=cast(int | None, payload["bm25_rank"]),
            vector_rank=cast(int | None, payload["vector_rank"]),
            bm25_score=cast(float | None, payload["bm25_score"]),
            vector_score=cast(float | None, payload["vector_score"]),
            channels=tuple(sorted(cast(set[str], payload["channels"]))),
        )
        for payload in state.values()
    ]

    fused.sort(
        key=lambda item: (
            item.fused_score,
            item.bm25_score or 0.0,
            item.vector_score or 0.0,
        ),
        reverse=True,
    )

    return tuple(fused[:top_k])


def default_source_fields() -> list[str]:
    """检索阶段需要返回的字段。"""

    return [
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
        "retrieval_text",
        "content",
        "source_url",
        "metadata",
    ]


class LegalHybridRetriever:
    """Elasticsearch 法律混合检索器。"""

    def __init__(
        self,
        *,
        client: Elasticsearch,
        index_name: str,
        settings: RetrievalSettings | None = None,
    ) -> None:
        self.client = client
        self.index_name = index_name
        self.settings = settings or RetrievalSettings()

    def bm25_search(
        self,
        *,
        query: str,
        filters: LegalSearchFilters,
        top_k: int | None = None,
    ) -> tuple[SearchHit, ...]:
        resolved_top_k = top_k or self.settings.bm25_top_k

        filter_clauses = filters.to_elasticsearch_filters()

        must_clause: dict[str, Any] = {
            "multi_match": {
                "query": query,
                "fields": [
                    "title^3",
                    "canonical_title^3",
                    "article_heading^2",
                    "retrieval_text^2",
                    "content",
                ],
            }
        }

        response = response_body(
            self.client.search(
                index=self.index_name,
                size=resolved_top_k,
                track_total_hits=True,
                source={"includes": default_source_fields()},
                query={
                    "bool": {
                        "must": [
                            must_clause,
                        ],
                        "filter": filter_clauses,
                    }
                },
            )
        )

        return parse_search_hits(
            response,
            channel="bm25",
        )

    def vector_search(
        self,
        *,
        query_vector: Sequence[float],
        filters: LegalSearchFilters,
        top_k: int | None = None,
        num_candidates: int | None = None,
    ) -> tuple[SearchHit, ...]:
        resolved_top_k = top_k or self.settings.vector_top_k
        resolved_candidates = num_candidates or self.settings.vector_num_candidates

        filter_clauses = filters.to_elasticsearch_filters()

        knn_query: dict[str, Any] = {
            "field": "embedding",
            "query_vector": list(query_vector),
            "k": resolved_top_k,
            "num_candidates": resolved_candidates,
        }

        if filter_clauses:
            knn_query["filter"] = filter_clauses

        response = response_body(
            self.client.search(
                index=self.index_name,
                size=resolved_top_k,
                source={"includes": default_source_fields()},
                knn=knn_query,
            )
        )

        return parse_search_hits(
            response,
            channel="vector",
        )

    def hybrid_search(
        self,
        *,
        query: str,
        query_vector: Sequence[float],
        filters: LegalSearchFilters | None = None,
    ) -> HybridSearchResult:
        resolved_filters = filters or LegalSearchFilters(
            dataset_partitions=(self.settings.default_dataset_partition,)
        )

        bm25_hits = self.bm25_search(
            query=query,
            filters=resolved_filters,
            top_k=self.settings.bm25_top_k,
        )

        vector_hits = self.vector_search(
            query_vector=query_vector,
            filters=resolved_filters,
            top_k=self.settings.vector_top_k,
            num_candidates=self.settings.vector_num_candidates,
        )

        fused_hits = reciprocal_rank_fusion(
            bm25_hits=bm25_hits,
            vector_hits=vector_hits,
            rrf_k=self.settings.rrf_k,
            top_k=self.settings.rrf_top_k,
        )

        return HybridSearchResult(
            query=query,
            filters=resolved_filters,
            bm25_hits=bm25_hits,
            vector_hits=vector_hits,
            fused_hits=fused_hits[: self.settings.final_top_k],
        )


def build_default_hybrid_retriever(
    *,
    client: Elasticsearch,
    settings: RetrievalSettings | None = None,
) -> LegalHybridRetriever:
    """使用 .env 中的 Elasticsearch read alias 创建检索器。"""

    elasticsearch_settings = ElasticsearchSettings()

    return LegalHybridRetriever(
        client=client,
        index_name=elasticsearch_settings.read_alias,
        settings=settings,
    )
