from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from langchain_core.documents import Document
from pydantic import field_validator
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)

from legal_rag.core.config import PROJECT_ROOT


class ContextPackError(RuntimeError):
    """Context Pack 构建失败。"""


class ContextPackSettings(BaseSettings):
    """Context Pack 构建配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="CONTEXT_PACK_",
        env_ignore_empty=True,
        extra="ignore",
    )

    max_items: int = 5
    max_chars_per_item: int = 1800
    include_scores: bool = True
    citation_prefix: str = "C"

    @field_validator(
        "max_items",
        "max_chars_per_item",
    )
    @classmethod
    def validate_positive_int(
        cls,
        value: int,
    ) -> int:
        if value <= 0:
            raise ValueError("Context Pack 数值配置必须大于 0")

        return value

    @field_validator("citation_prefix")
    @classmethod
    def validate_citation_prefix(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("citation_prefix 不能为空")

        return normalized


@dataclass(frozen=True, slots=True)
class ContextEvidence:
    """单条法律证据。"""

    citation_id: str
    rank: int
    chunk_id: str
    document_id: str
    title: str
    article_number: str | None
    article_heading: str | None
    law_type: str | None
    status: str | None
    office: str | None
    publish_date: str | None
    effective_date_candidate: str | None
    source_url: str | None
    dataset_partition: str | None
    content: str
    content_char_count: int
    retrieval_channels: tuple[str, ...]
    retrieval_bm25_rank: int | None
    retrieval_vector_rank: int | None
    retrieval_fused_score: float | None
    rerank_score: float | None
    rerank_rank: int | None
    rerank_original_rank: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_id": self.citation_id,
            "rank": self.rank,
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "title": self.title,
            "article_number": self.article_number,
            "article_heading": self.article_heading,
            "law_type": self.law_type,
            "status": self.status,
            "office": self.office,
            "publish_date": self.publish_date,
            "effective_date_candidate": self.effective_date_candidate,
            "source_url": self.source_url,
            "dataset_partition": self.dataset_partition,
            "content": self.content,
            "content_char_count": self.content_char_count,
            "retrieval_channels": list(self.retrieval_channels),
            "retrieval_bm25_rank": self.retrieval_bm25_rank,
            "retrieval_vector_rank": self.retrieval_vector_rank,
            "retrieval_fused_score": self.retrieval_fused_score,
            "rerank_score": self.rerank_score,
            "rerank_rank": self.rerank_rank,
            "rerank_original_rank": self.rerank_original_rank,
        }


@dataclass(frozen=True, slots=True)
class ContextPack:
    """供大模型使用的标准法律上下文包。"""

    query: str
    generated_at_utc: str
    evidence: tuple[ContextEvidence, ...]
    answer_rules: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "generated_at_utc": self.generated_at_utc,
            "evidence_count": len(self.evidence),
            "answer_rules": list(self.answer_rules),
            "evidence": [item.to_dict() for item in self.evidence],
        }

    def to_prompt_context(
        self,
        *,
        include_scores: bool = True,
    ) -> str:
        lines: list[str] = []

        lines.append("【用户问题】")
        lines.append(self.query)
        lines.append("")
        lines.append("【回答规则】")

        for index, rule in enumerate(
            self.answer_rules,
            start=1,
        ):
            lines.append(f"{index}. {rule}")

        lines.append("")
        lines.append("【可用法律证据】")

        for item in self.evidence:
            lines.append("")
            lines.append(f"[{item.citation_id}] {item.title}")

            metadata_parts: list[str] = []

            if item.article_number:
                metadata_parts.append(f"条号：{item.article_number}")

            if item.law_type:
                metadata_parts.append(f"文件类型：{item.law_type}")

            if item.status:
                metadata_parts.append(f"效力状态：{item.status}")

            if item.office:
                metadata_parts.append(f"制定机关：{item.office}")

            if item.publish_date:
                metadata_parts.append(f"公布日期：{item.publish_date}")

            if item.effective_date_candidate:
                metadata_parts.append(f"施行/生效日期候选：{item.effective_date_candidate}")

            if metadata_parts:
                lines.append("；".join(metadata_parts))

            if item.source_url:
                lines.append(f"来源：{item.source_url}")

            if include_scores:
                score_parts: list[str] = []

                if item.rerank_score is not None:
                    score_parts.append(f"rerank_score={item.rerank_score:.6f}")

                if item.retrieval_fused_score is not None:
                    score_parts.append(f"rrf_score={item.retrieval_fused_score:.6f}")

                if item.retrieval_bm25_rank is not None:
                    score_parts.append(f"bm25_rank={item.retrieval_bm25_rank}")

                if item.retrieval_vector_rank is not None:
                    score_parts.append(f"vector_rank={item.retrieval_vector_rank}")

                if score_parts:
                    lines.append("检索信息：" + "；".join(score_parts))

            lines.append("证据内容：")
            lines.append(item.content)

        return "\n".join(lines)


def _string_or_none(
    value: Any,
) -> str | None:
    if value is None:
        return None

    normalized = str(value).strip()

    return normalized or None


def _string_required(
    value: Any,
    *,
    field_name: str,
) -> str:
    normalized = _string_or_none(value)

    if normalized is None:
        raise ContextPackError(f"{field_name} 不能为空")

    return normalized


def _int_or_none(
    value: Any,
) -> int | None:
    if value is None:
        return None

    if isinstance(value, bool):
        return None

    if isinstance(value, int):
        return value

    try:
        return int(str(value).strip())

    except ValueError:
        return None


def _float_or_none(
    value: Any,
) -> float | None:
    if value is None:
        return None

    if isinstance(value, bool):
        return None

    if isinstance(value, int | float):
        return float(value)

    try:
        return float(str(value).strip())

    except ValueError:
        return None


def _channels(
    value: Any,
) -> tuple[str, ...]:
    if isinstance(value, list | tuple):
        return tuple(str(item).strip() for item in value if str(item).strip())

    if isinstance(value, str) and value.strip():
        return (value.strip(),)

    return ()


def truncate_text(
    text: str,
    *,
    max_chars: int,
) -> str:
    normalized = text.strip()

    if len(normalized) <= max_chars:
        return normalized

    return normalized[:max_chars].rstrip() + "\n……【内容已截断】"


def document_to_context_evidence(
    *,
    document: Document,
    rank: int,
    citation_id: str,
    settings: ContextPackSettings,
) -> ContextEvidence:
    metadata = document.metadata

    content = truncate_text(
        document.page_content,
        max_chars=settings.max_chars_per_item,
    )

    if not content:
        raise ContextPackError("Document.page_content 不能为空")

    chunk_id = _string_required(
        metadata.get("chunk_id"),
        field_name="chunk_id",
    )

    document_id = _string_required(
        metadata.get("document_id"),
        field_name="document_id",
    )

    title = _string_required(
        metadata.get("title"),
        field_name="title",
    )

    return ContextEvidence(
        citation_id=citation_id,
        rank=rank,
        chunk_id=chunk_id,
        document_id=document_id,
        title=title,
        article_number=_string_or_none(metadata.get("article_number")),
        article_heading=_string_or_none(metadata.get("article_heading")),
        law_type=_string_or_none(metadata.get("law_type")),
        status=_string_or_none(metadata.get("status")),
        office=_string_or_none(metadata.get("office")),
        publish_date=_string_or_none(metadata.get("publish_date")),
        effective_date_candidate=_string_or_none(metadata.get("effective_date_candidate")),
        source_url=_string_or_none(metadata.get("source_url")),
        dataset_partition=_string_or_none(metadata.get("dataset_partition")),
        content=content,
        content_char_count=len(content),
        retrieval_channels=_channels(metadata.get("retrieval_channels")),
        retrieval_bm25_rank=_int_or_none(metadata.get("retrieval_bm25_rank")),
        retrieval_vector_rank=_int_or_none(metadata.get("retrieval_vector_rank")),
        retrieval_fused_score=_float_or_none(metadata.get("retrieval_fused_score")),
        rerank_score=_float_or_none(metadata.get("rerank_score")),
        rerank_rank=_int_or_none(metadata.get("rerank_rank")),
        rerank_original_rank=_int_or_none(metadata.get("rerank_original_rank")),
    )


def default_answer_rules() -> tuple[str, ...]:
    """给大模型的默认法律回答约束。"""

    return (
        "只能依据【可用法律证据】回答，不得编造法条、案例或来源。",
        "涉及具体结论时必须引用证据编号，例如 [C1]。",
        "证据不足时，应明确说明现有证据不足，不能强行给出确定结论。",
        "优先使用效力状态为有效的法律、行政法规、司法解释等现行规范。",
        "回答仅作为法律信息参考，不构成正式法律意见。",
    )


def build_context_pack(
    *,
    query: str,
    documents: Sequence[Document],
    settings: ContextPackSettings | None = None,
) -> ContextPack:
    resolved = settings if settings is not None else ContextPackSettings()

    normalized_query = query.strip()

    if not normalized_query:
        raise ContextPackError("query 不能为空")

    selected_documents = list(documents[: resolved.max_items])

    if not selected_documents:
        raise ContextPackError("documents 不能为空")

    evidence: list[ContextEvidence] = []

    for index, document in enumerate(
        selected_documents,
        start=1,
    ):
        citation_id = f"{resolved.citation_prefix}{index}"

        evidence.append(
            document_to_context_evidence(
                document=document,
                rank=index,
                citation_id=citation_id,
                settings=resolved,
            )
        )

    return ContextPack(
        query=normalized_query,
        generated_at_utc=datetime.now(UTC).isoformat(),
        evidence=tuple(evidence),
        answer_rules=default_answer_rules(),
    )
