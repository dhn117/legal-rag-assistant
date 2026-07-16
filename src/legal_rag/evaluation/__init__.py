"""法律 RAG 自动评测模块。"""

from legal_rag.evaluation.answer_quality_cases import (
    ApiAnswerQualityCase,
    api_answer_quality_case_from_dict,
    load_api_answer_quality_cases,
)
from legal_rag.evaluation.answer_quality_metrics import (
    ApiAnswerQualityOutcome,
    ApiAnswerQualityResult,
    evaluate_api_answer_quality_case,
    has_citation_marker,
    has_direct_answer,
)
from legal_rag.evaluation.api_routing_cases import (
    ApiRoutingEvaluationCase,
    api_routing_case_from_dict,
    load_api_routing_evaluation_cases,
)
from legal_rag.evaluation.api_routing_metrics import (
    ApiRoutingEvaluationResult,
    ApiRoutingHttpOutcome,
    contains_all_terms,
    evaluate_api_routing_case,
)
from legal_rag.evaluation.cases import (
    EvaluationCase,
    evaluation_case_from_dict,
    load_evaluation_cases,
)
from legal_rag.evaluation.chat_cases import (
    ApiChatEvaluationCase,
    ApiChatTurnCase,
    chat_evaluation_case_from_dict,
    chat_turn_case_from_dict,
    load_api_chat_evaluation_cases,
)
from legal_rag.evaluation.chat_metrics import (
    ApiChatHttpOutcome,
    ApiChatScenarioEvaluationResult,
    ApiChatTurnEvaluationResult,
    evaluate_api_chat_turn,
)
from legal_rag.evaluation.config import EvaluationSettings
from legal_rag.evaluation.metrics import (
    CaseEvaluationResult,
    EvaluationEvidence,
    EvaluationOutcome,
    evaluate_case_result,
    evidence_article_matches_any,
    evidence_title_matches_any,
    text_contains_any,
)
from legal_rag.evaluation.reporting import (
    EvaluationReportSummary,
    failed_results,
    load_eval_report,
    render_markdown_report,
    summarize_eval_report,
    truncate_text,
    write_failed_cases_jsonl,
    write_markdown_report,
)

__all__ = [
    "load_api_chat_evaluation_cases",
    "evaluate_api_chat_turn",
    "chat_turn_case_from_dict",
    "chat_evaluation_case_from_dict",
    "ApiChatTurnEvaluationResult",
    "ApiChatTurnCase",
    "ApiChatScenarioEvaluationResult",
    "ApiChatHttpOutcome",
    "ApiChatEvaluationCase",
    "ApiAnswerQualityCase",
    "ApiAnswerQualityOutcome",
    "ApiAnswerQualityResult",
    "ApiRoutingEvaluationCase",
    "ApiRoutingEvaluationResult",
    "ApiRoutingHttpOutcome",
    "CaseEvaluationResult",
    "EvaluationCase",
    "EvaluationEvidence",
    "EvaluationOutcome",
    "EvaluationReportSummary",
    "EvaluationSettings",
    "api_answer_quality_case_from_dict",
    "api_routing_case_from_dict",
    "contains_all_terms",
    "evaluate_api_answer_quality_case",
    "evaluate_api_routing_case",
    "evaluate_case_result",
    "evaluation_case_from_dict",
    "evidence_article_matches_any",
    "evidence_title_matches_any",
    "failed_results",
    "has_citation_marker",
    "has_direct_answer",
    "load_api_answer_quality_cases",
    "load_api_routing_evaluation_cases",
    "load_eval_report",
    "load_evaluation_cases",
    "render_markdown_report",
    "summarize_eval_report",
    "text_contains_any",
    "truncate_text",
    "write_failed_cases_jsonl",
    "write_markdown_report",
]
