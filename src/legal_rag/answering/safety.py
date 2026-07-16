from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from pydantic import field_validator
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)

from legal_rag.answering.service import (
    CitationValidationResult,
    LegalAnswerResult,
    validate_answer_citations,
)
from legal_rag.context import ContextPack
from legal_rag.core.config import PROJECT_ROOT


class AnswerSafetySettings(BaseSettings):
    """最终答案安全门控配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="ANSWER_SAFETY_",
        env_ignore_empty=True,
        extra="ignore",
    )

    min_evidence_count: int = 1
    min_top_rerank_score: float = -5.0
    require_legal_query: bool = True
    required_disclaimer: str = "提示：以上仅为法律信息参考，不构成正式法律意见。"
    legal_query_keywords: str = (
        "法律,法规,法条,合同,劳动,用工,工资,报酬,"
        "试用期,赔偿,解除,辞退,社保,仲裁,诉讼,"
        "责任,权利,义务,规定,第,条"
    )

    @field_validator("min_evidence_count")
    @classmethod
    def validate_min_evidence_count(
        cls,
        value: int,
    ) -> int:
        if value <= 0:
            raise ValueError("ANSWER_SAFETY_MIN_EVIDENCE_COUNT 必须大于 0")

        return value

    @field_validator("required_disclaimer")
    @classmethod
    def validate_required_disclaimer(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("ANSWER_SAFETY_REQUIRED_DISCLAIMER 不能为空")

        return normalized


@dataclass(frozen=True, slots=True)
class QueryScopeAssessment:
    """问题是否属于法律问答范围。"""

    query: str
    in_scope: bool
    matched_keywords: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "in_scope": self.in_scope,
            "matched_keywords": list(self.matched_keywords),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class EvidenceSafetyAssessment:
    """证据充分性检查结果。"""

    evidence_count: int
    min_evidence_count: int
    top_rerank_score: float | None
    min_top_rerank_score: float
    passed: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_count": self.evidence_count,
            "min_evidence_count": self.min_evidence_count,
            "top_rerank_score": self.top_rerank_score,
            "min_top_rerank_score": self.min_top_rerank_score,
            "passed": self.passed,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class SafeAnswerResult:
    """安全门控后的最终回答结果。"""

    query: str
    status: str
    final_answer: str
    refusal_reason: str | None
    query_scope: QueryScopeAssessment
    evidence_assessment: EvidenceSafetyAssessment | None
    citation_validation: CitationValidationResult | None
    disclaimer_present: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "status": self.status,
            "final_answer": self.final_answer,
            "refusal_reason": self.refusal_reason,
            "query_scope": self.query_scope.to_dict(),
            "evidence_assessment": (
                self.evidence_assessment.to_dict() if self.evidence_assessment is not None else None
            ),
            "citation_validation": (
                self.citation_validation.to_dict() if self.citation_validation is not None else None
            ),
            "disclaimer_present": self.disclaimer_present,
            "passed": self.passed,
        }


def get_legal_keywords(
    settings: AnswerSafetySettings,
) -> tuple[str, ...]:
    return tuple(item.strip() for item in settings.legal_query_keywords.split(",") if item.strip())


def assess_query_scope(
    *,
    query: str,
    settings: AnswerSafetySettings,
) -> QueryScopeAssessment:
    normalized_query = query.strip()

    if not normalized_query:
        return QueryScopeAssessment(
            query=query,
            in_scope=False,
            matched_keywords=(),
            reason="问题为空",
        )

    if not settings.require_legal_query:
        return QueryScopeAssessment(
            query=normalized_query,
            in_scope=True,
            matched_keywords=(),
            reason="法律问题范围检查已关闭",
        )

    keywords = get_legal_keywords(settings)

    matched = tuple(keyword for keyword in keywords if keyword in normalized_query)

    article_pattern_matched = bool(
        re.search(
            r"第[一二三四五六七八九十百千万零〇0-9]+条",
            normalized_query,
        )
    )

    if matched or article_pattern_matched:
        return QueryScopeAssessment(
            query=normalized_query,
            in_scope=True,
            matched_keywords=matched,
            reason="命中法律领域关键词或条文表达",
        )

    return QueryScopeAssessment(
        query=normalized_query,
        in_scope=False,
        matched_keywords=(),
        reason="未命中法律领域关键词，拒绝进入法律 RAG 回答链路",
    )


def assess_context_evidence(
    *,
    context_pack: ContextPack,
    settings: AnswerSafetySettings,
) -> EvidenceSafetyAssessment:
    evidence_count = len(context_pack.evidence)

    scores = [item.rerank_score for item in context_pack.evidence if item.rerank_score is not None]

    top_rerank_score = max(scores) if scores else None

    reasons: list[str] = []

    if evidence_count < settings.min_evidence_count:
        reasons.append("证据数量不足")

    if top_rerank_score is None:
        reasons.append("缺少 rerank_score，无法判断证据相关性")

    elif top_rerank_score < settings.min_top_rerank_score:
        reasons.append("最高 rerank_score 低于安全阈值")

    return EvidenceSafetyAssessment(
        evidence_count=evidence_count,
        min_evidence_count=settings.min_evidence_count,
        top_rerank_score=top_rerank_score,
        min_top_rerank_score=settings.min_top_rerank_score,
        passed=not reasons,
        reasons=tuple(reasons),
    )


def has_required_disclaimer(
    *,
    answer: str,
    settings: AnswerSafetySettings,
) -> bool:
    return settings.required_disclaimer in answer


def append_disclaimer_if_missing(
    *,
    answer: str,
    settings: AnswerSafetySettings,
) -> str:
    cleaned = answer.strip()

    if has_required_disclaimer(
        answer=cleaned,
        settings=settings,
    ):
        return cleaned

    if not cleaned:
        return settings.required_disclaimer

    return f"{cleaned}\n\n{settings.required_disclaimer}"


def remove_invalid_citations(
    *,
    answer: str,
    context_pack: ContextPack,
) -> str:
    available = {item.citation_id for item in context_pack.evidence}

    def replace_match(
        match: re.Match[str],
    ) -> str:
        citation_id = match.group(1)

        if citation_id in available:
            return match.group(0)

        return ""

    return re.sub(
        r"\[(C\d+)\]",
        replace_match,
        answer,
    )


def ensure_at_least_one_citation(
    *,
    answer: str,
    context_pack: ContextPack,
) -> str:
    validation = validate_answer_citations(
        answer=answer,
        context_pack=context_pack,
        require_citation=True,
    )

    if validation.passed:
        return answer.strip()

    if not context_pack.evidence:
        return answer.strip()

    first_citation = context_pack.evidence[0].citation_id

    return (f"{answer.strip()}\n\n参考依据：[{first_citation}]").strip()


def normalize_answer_for_safety(
    *,
    answer: str,
    context_pack: ContextPack,
    settings: AnswerSafetySettings,
) -> str:
    without_invalid = remove_invalid_citations(
        answer=answer,
        context_pack=context_pack,
    )

    with_citation = ensure_at_least_one_citation(
        answer=without_invalid,
        context_pack=context_pack,
    )

    return append_disclaimer_if_missing(
        answer=with_citation,
        settings=settings,
    )


def build_refusal_answer(
    *,
    reason: str,
    settings: AnswerSafetySettings,
) -> str:
    return (
        "现有证据不足以回答该问题，不能强行给出确定结论。"
        f"原因：{reason}\n\n"
        f"{settings.required_disclaimer}"
    )


def build_query_refusal_result(
    *,
    query: str,
    query_scope: QueryScopeAssessment,
    settings: AnswerSafetySettings,
) -> SafeAnswerResult:
    final_answer = build_refusal_answer(
        reason=query_scope.reason,
        settings=settings,
    )

    return SafeAnswerResult(
        query=query,
        status="refused",
        final_answer=final_answer,
        refusal_reason=query_scope.reason,
        query_scope=query_scope,
        evidence_assessment=None,
        citation_validation=None,
        disclaimer_present=has_required_disclaimer(
            answer=final_answer,
            settings=settings,
        ),
        passed=True,
    )


def finalize_generated_answer(
    *,
    answer_result: LegalAnswerResult,
    context_pack: ContextPack,
    query_scope: QueryScopeAssessment,
    settings: AnswerSafetySettings,
) -> SafeAnswerResult:
    evidence_assessment = assess_context_evidence(
        context_pack=context_pack,
        settings=settings,
    )

    if not evidence_assessment.passed:
        reason = "；".join(evidence_assessment.reasons)

        final_answer = build_refusal_answer(
            reason=reason,
            settings=settings,
        )

        return SafeAnswerResult(
            query=answer_result.query,
            status="refused",
            final_answer=final_answer,
            refusal_reason=reason,
            query_scope=query_scope,
            evidence_assessment=evidence_assessment,
            citation_validation=None,
            disclaimer_present=has_required_disclaimer(
                answer=final_answer,
                settings=settings,
            ),
            passed=True,
        )

    normalized_answer = normalize_answer_for_safety(
        answer=answer_result.final_answer,
        context_pack=context_pack,
        settings=settings,
    )

    citation_validation = validate_answer_citations(
        answer=normalized_answer,
        context_pack=context_pack,
        require_citation=True,
    )

    disclaimer_present = has_required_disclaimer(
        answer=normalized_answer,
        settings=settings,
    )

    passed = (
        query_scope.in_scope
        and evidence_assessment.passed
        and citation_validation.passed
        and disclaimer_present
    )

    return SafeAnswerResult(
        query=answer_result.query,
        status="answered" if passed else "needs_review",
        final_answer=normalized_answer,
        refusal_reason=None,
        query_scope=query_scope,
        evidence_assessment=evidence_assessment,
        citation_validation=citation_validation,
        disclaimer_present=disclaimer_present,
        passed=passed,
    )
