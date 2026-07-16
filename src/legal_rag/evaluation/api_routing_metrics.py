from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from legal_rag.evaluation.api_routing_cases import ApiRoutingEvaluationCase


@dataclass(frozen=True, slots=True)
class ApiRoutingHttpOutcome:
    status_code: int
    body: dict[str, Any]
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ApiRoutingEvaluationResult:
    case_id: str
    query: str
    passed: bool
    checks: dict[str, bool]
    outcome: ApiRoutingHttpOutcome

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "query": self.query,
            "passed": self.passed,
            "checks": self.checks,
            "outcome": {
                "status_code": self.outcome.status_code,
                "body": self.outcome.body,
                "error": self.outcome.error,
            },
        }


def contains_all_terms(
    text: str,
    terms: tuple[str, ...],
) -> bool:
    return all(term in text for term in terms)


def evaluate_api_routing_case(
    *,
    case: ApiRoutingEvaluationCase,
    outcome: ApiRoutingHttpOutcome,
) -> ApiRoutingEvaluationResult:
    body = outcome.body

    query_route = body.get("query_route", {})
    if not isinstance(query_route, dict):
        query_route = {}

    final_answer = str(body.get("final_answer", ""))
    refusal_reason = str(body.get("refusal_reason", ""))
    retrieval_query = str(body.get("retrieval_query", ""))

    refusal_text = final_answer + "\n" + refusal_reason

    invalid_citations = body.get("citation_validation", {})
    invalid_citation_values: list[str] = []

    if isinstance(invalid_citations, dict):
        raw_invalid = invalid_citations.get("invalid_citations", [])
        if isinstance(raw_invalid, list):
            invalid_citation_values = [str(item) for item in raw_invalid]

    checks = {
        "http_status_matches": (outcome.status_code == case.expected_http_status),
        "answer_status_matches": (str(body.get("status", "")) == case.expected_answer_status),
        "route_type_matches": (str(query_route.get("route_type", "")) == case.expected_route_type),
        "supported_matches": (bool(query_route.get("supported", False)) is case.expected_supported),
        "retrieval_query_terms_present": contains_all_terms(
            retrieval_query,
            case.expected_retrieval_query_terms,
        ),
        "answer_terms_present": contains_all_terms(
            final_answer,
            case.expected_answer_terms,
        ),
        "refusal_terms_present": contains_all_terms(
            refusal_text,
            case.expected_refusal_terms,
        ),
        "invalid_citations_empty": not invalid_citation_values,
        "no_runtime_error": outcome.error is None,
    }

    return ApiRoutingEvaluationResult(
        case_id=case.case_id,
        query=case.query,
        passed=all(checks.values()),
        checks=checks,
        outcome=outcome,
    )
