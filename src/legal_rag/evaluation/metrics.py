from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from legal_rag.evaluation.cases import (
    EvaluationCase,
)


@dataclass(frozen=True, slots=True)
class EvaluationEvidence:
    """评测用证据摘要。"""

    citation_id: str
    title: str
    article_number: str | None
    content: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "citation_id": self.citation_id,
            "title": self.title,
            "article_number": self.article_number,
            "content": self.content,
        }


@dataclass(frozen=True, slots=True)
class EvaluationOutcome:
    """一次 RAG 回答的可评测结果。"""

    case_id: str
    query: str
    status: str
    final_answer: str
    pipeline_passed: bool
    disclaimer_present: bool
    retrieved_document_count: int
    reranked_document_count: int
    context_evidence_count: int
    evidence: tuple[EvaluationEvidence, ...]
    used_citations: tuple[str, ...]
    invalid_citations: tuple[str, ...]
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "query": self.query,
            "status": self.status,
            "final_answer": self.final_answer,
            "pipeline_passed": self.pipeline_passed,
            "disclaimer_present": self.disclaimer_present,
            "retrieved_document_count": (self.retrieved_document_count),
            "reranked_document_count": (self.reranked_document_count),
            "context_evidence_count": (self.context_evidence_count),
            "evidence": [item.to_dict() for item in self.evidence],
            "used_citations": list(self.used_citations),
            "invalid_citations": list(self.invalid_citations),
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class CaseEvaluationResult:
    """单条评测结果。"""

    case_id: str
    query: str
    checks: dict[str, bool]
    passed: bool
    outcome: EvaluationOutcome

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "query": self.query,
            "checks": self.checks,
            "passed": self.passed,
            "outcome": self.outcome.to_dict(),
        }


def text_contains_any(
    *,
    text: str,
    candidates: tuple[str, ...],
) -> bool:
    if not candidates:
        return True

    return any(candidate in text for candidate in candidates)


def evidence_title_matches_any(
    *,
    evidence: tuple[EvaluationEvidence, ...],
    candidates: tuple[str, ...],
) -> bool:
    if not candidates:
        return True

    return any(candidate in item.title for item in evidence for candidate in candidates)


def evidence_article_matches_any(
    *,
    evidence: tuple[EvaluationEvidence, ...],
    candidates: tuple[str, ...],
) -> bool:
    if not candidates:
        return True

    article_numbers = tuple(item.article_number or "" for item in evidence)

    return any(
        candidate in article_number
        for article_number in article_numbers
        for candidate in candidates
    )


def evaluate_case_result(
    *,
    case: EvaluationCase,
    outcome: EvaluationOutcome,
) -> CaseEvaluationResult:
    if case.expected_refusal:
        retrieved_count_passed = outcome.retrieved_document_count == case.min_retrieved_count
        reranked_count_passed = outcome.reranked_document_count == case.min_reranked_count
        context_count_passed = outcome.context_evidence_count == case.min_context_evidence_count
    else:
        retrieved_count_passed = outcome.retrieved_document_count >= case.min_retrieved_count
        reranked_count_passed = outcome.reranked_document_count >= case.min_reranked_count
        context_count_passed = outcome.context_evidence_count >= case.min_context_evidence_count

    citation_check = True if not case.citation_required else bool(outcome.used_citations)

    checks = {
        "status_matches": (outcome.status == case.expected_status),
        "pipeline_passed": outcome.pipeline_passed,
        "retrieved_count_passed": retrieved_count_passed,
        "reranked_count_passed": reranked_count_passed,
        "context_count_passed": context_count_passed,
        "invalid_citations_empty": (len(outcome.invalid_citations) == 0),
        "citation_requirement_passed": citation_check,
        "disclaimer_present": outcome.disclaimer_present,
        "expected_answer_terms_present": text_contains_any(
            text=outcome.final_answer,
            candidates=case.expected_answer_terms_any,
        ),
        "expected_evidence_title_present": (
            evidence_title_matches_any(
                evidence=outcome.evidence,
                candidates=case.expected_evidence_titles_any,
            )
        ),
        "expected_evidence_article_present": (
            evidence_article_matches_any(
                evidence=outcome.evidence,
                candidates=case.expected_evidence_articles_any,
            )
        ),
        "no_runtime_error": outcome.error is None,
    }

    return CaseEvaluationResult(
        case_id=case.case_id,
        query=case.query,
        checks=checks,
        passed=all(checks.values()),
        outcome=outcome,
    )
