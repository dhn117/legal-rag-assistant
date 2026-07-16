"""法律 RAG 最终回答生成模块。"""

from legal_rag.answering.config import (
    AnswerSettings,
)
from legal_rag.answering.safety import (
    AnswerSafetySettings,
    EvidenceSafetyAssessment,
    QueryScopeAssessment,
    SafeAnswerResult,
    append_disclaimer_if_missing,
    assess_context_evidence,
    assess_query_scope,
    build_query_refusal_result,
    build_refusal_answer,
    finalize_generated_answer,
    get_legal_keywords,
    has_required_disclaimer,
    normalize_answer_for_safety,
    remove_invalid_citations,
)
from legal_rag.answering.service import (
    AnswerGenerationError,
    CitationValidationResult,
    LegalAnswerResult,
    LegalRagAnswerGenerator,
    build_legal_answer_messages,
    ensure_citation_policy,
    extract_citation_ids,
    validate_answer_citations,
)

__all__ = [
    "AnswerGenerationError",
    "AnswerSafetySettings",
    "AnswerSettings",
    "CitationValidationResult",
    "EvidenceSafetyAssessment",
    "LegalAnswerResult",
    "LegalRagAnswerGenerator",
    "QueryScopeAssessment",
    "SafeAnswerResult",
    "append_disclaimer_if_missing",
    "assess_context_evidence",
    "assess_query_scope",
    "build_legal_answer_messages",
    "build_query_refusal_result",
    "build_refusal_answer",
    "ensure_citation_policy",
    "extract_citation_ids",
    "finalize_generated_answer",
    "get_legal_keywords",
    "has_required_disclaimer",
    "normalize_answer_for_safety",
    "remove_invalid_citations",
    "validate_answer_citations",
]
