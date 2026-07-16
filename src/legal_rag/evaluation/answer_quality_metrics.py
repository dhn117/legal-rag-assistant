from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from legal_rag.evaluation.answer_quality_cases import ApiAnswerQualityCase


@dataclass(frozen=True, slots=True)
class ApiAnswerQualityOutcome:
    status_code: int
    body: dict[str, Any]
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ApiAnswerQualityResult:
    case_id: str
    query: str
    passed: bool
    score: float
    checks: dict[str, bool]
    outcome: ApiAnswerQualityOutcome

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "query": self.query,
            "passed": self.passed,
            "score": self.score,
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


def contains_no_forbidden_terms(
    text: str,
    terms: tuple[str, ...],
) -> bool:
    return all(term not in text for term in terms)


def has_citation_marker(text: str) -> bool:
    return bool(re.search(r"\[C\d+\]", text))


def has_direct_answer(
    *,
    text: str,
    query: str,
) -> bool:
    stripped = text.strip()

    if not stripped:
        return False

    first_line = stripped.splitlines()[0].strip()

    if not first_line:
        return False

    weak_openings = (
        "根据",
        "依据",
        "按照",
        "从提供的证据看",
        "现有证据显示",
    )

    if any(first_line.startswith(opening) for opening in weak_openings):
        return False

    if "吗" in query:
        return any(
            term in first_line
            for term in (
                "可以",
                "不可以",
                "不得",
                "不能",
                "应当",
                "不应",
            )
        )

    return len(first_line) >= 6


def extract_used_citations(body: dict[str, Any]) -> tuple[str, ...]:
    citation_validation = body.get("citation_validation", {})

    if not isinstance(citation_validation, dict):
        return ()

    used_citations = citation_validation.get("used_citations", [])

    if not isinstance(used_citations, list):
        return ()

    return tuple(str(item) for item in used_citations)


def extract_invalid_citations(body: dict[str, Any]) -> tuple[str, ...]:
    citation_validation = body.get("citation_validation", {})

    if not isinstance(citation_validation, dict):
        return ()

    invalid_citations = citation_validation.get("invalid_citations", [])

    if not isinstance(invalid_citations, list):
        return ()

    return tuple(str(item) for item in invalid_citations)


def calculate_score(
    checks: dict[str, bool],
) -> float:
    if not checks:
        return 0.0

    passed_count = sum(1 for passed in checks.values() if passed)
    return passed_count / len(checks)


def evaluate_api_answer_quality_case(
    *,
    case: ApiAnswerQualityCase,
    outcome: ApiAnswerQualityOutcome,
) -> ApiAnswerQualityResult:
    body = outcome.body

    query_route = body.get("query_route", {})
    if not isinstance(query_route, dict):
        query_route = {}

    final_answer = str(body.get("final_answer", ""))
    status = str(body.get("status", ""))

    used_citations = extract_used_citations(body)
    invalid_citations = extract_invalid_citations(body)

    checks = {
        "http_status_ok": outcome.status_code == 200,
        "no_runtime_error": outcome.error is None,
        "status_matches": status == case.expected_status,
        "route_type_matches": (str(query_route.get("route_type", "")) == case.expected_route_type),
        "expected_terms_present": contains_all_terms(
            final_answer,
            case.expected_terms,
        ),
        "forbidden_terms_absent": contains_no_forbidden_terms(
            final_answer,
            case.forbidden_terms,
        ),
        "used_citation_count_ok": (len(used_citations) >= case.min_used_citations),
        "invalid_citations_empty": not invalid_citations,
        "citation_marker_present": (
            True if case.min_used_citations == 0 else has_citation_marker(final_answer)
        ),
        "disclaimer_ok": (
            (not case.require_disclaimer)
            or bool(body.get("disclaimer_present", False))
            or "不构成正式法律意见" in final_answer
        ),
        "direct_answer_ok": (
            True
            if not case.require_direct_answer
            else has_direct_answer(
                text=final_answer,
                query=case.query,
            )
        ),
    }

    score = calculate_score(checks)

    return ApiAnswerQualityResult(
        case_id=case.case_id,
        query=case.query,
        passed=all(checks.values()),
        score=score,
        checks=checks,
        outcome=outcome,
    )
