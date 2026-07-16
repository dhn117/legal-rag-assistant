from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ApiErrorResponse(BaseModel):
    code: str
    detail: str
    request_id: str
    path: str | None = None
    method: str | None = None


class HealthResponse(BaseModel):
    status: str
    ready: bool
    elasticsearch: dict[str, Any]
    models: dict[str, Any]
    checks: dict[str, Any] = Field(default_factory=dict)
    startup: dict[str, Any] = Field(default_factory=dict)


class QueryRoutePayload(BaseModel):
    original_query: str
    normalized_query: str
    rewritten_query: str
    route_type: str
    in_scope: bool
    supported: bool
    dataset_partitions: list[str]
    statuses: list[str]
    matched_legal_keywords: list[str] = Field(default_factory=list)
    matched_history_keywords: list[str] = Field(default_factory=list)
    matched_supplemental_keywords: list[str] = Field(default_factory=list)
    matched_regions: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    partition: Literal[
        "current_core",
        "current_supplemental",
    ] = "current_core"
    statuses: list[str] = Field(default_factory=lambda: ["effective"])

    @field_validator("query")
    @classmethod
    def validate_query(cls, value: str) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("query 不能为空")

        return normalized

    @field_validator("statuses")
    @classmethod
    def validate_statuses(cls, value: list[str]) -> list[str]:
        normalized = [item.strip() for item in value if item.strip()]

        if not normalized:
            raise ValueError("statuses 不能为空")

        return normalized


class EvidenceItem(BaseModel):
    citation_id: str
    rank: int
    chunk_id: str
    document_id: str
    title: str
    article_number: str | None = None
    article_heading: str | None = None
    law_type: str | None = None
    status: str | None = None
    office: str | None = None
    publish_date: str | None = None
    effective_date_candidate: str | None = None
    source_url: str | None = None
    dataset_partition: str | None = None
    content: str
    retrieval_channels: list[str] = Field(default_factory=list)
    retrieval_bm25_rank: int | None = None
    retrieval_vector_rank: int | None = None
    retrieval_fused_score: float | None = None
    rerank_score: float | None = None
    rerank_rank: int | None = None
    rerank_original_rank: int | None = None


class SearchResponse(BaseModel):
    query: str
    retrieval_query: str
    partition: str
    statuses: list[str]
    query_route: QueryRoutePayload
    retrieved_document_count: int
    reranked_document_count: int
    context_evidence_count: int
    evidence: list[EvidenceItem]
    passed: bool


class AnswerRequest(SearchRequest):
    pass


class CitationValidationPayload(BaseModel):
    available_citations: list[str]
    used_citations: list[str]
    invalid_citations: list[str]
    passed: bool


class AnswerResponse(BaseModel):
    query: str
    retrieval_query: str
    partition: str
    statuses: list[str]
    query_route: QueryRoutePayload
    status: str
    final_answer: str
    refusal_reason: str | None = None
    retrieved_document_count: int
    reranked_document_count: int
    context_evidence_count: int
    evidence: list[EvidenceItem]
    citation_validation: CitationValidationPayload | None = None
    disclaimer_present: bool
    passed: bool


class ConversationRewritePayload(BaseModel):
    original_query: str
    standalone_query: str
    used_history: bool
    reason: str
    source_turn_ids: list[str]


class ChatRequest(SearchRequest):
    conversation_id: str | None = None


class ChatResponse(AnswerResponse):
    conversation_id: str
    turn_id: str
    user_query: str
    standalone_query: str
    conversation_rewrite: ConversationRewritePayload
    recent_turn_count: int
