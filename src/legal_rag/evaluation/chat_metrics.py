from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from legal_rag.evaluation.chat_cases import ApiChatTurnCase


@dataclass(frozen=True, slots=True)
class ApiChatHttpOutcome:
    status_code: int
    body: dict[str, Any]
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ApiChatTurnEvaluationResult:
    turn_id: str
    query: str
    passed: bool
    checks: dict[str, bool]
    outcome: ApiChatHttpOutcome

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_id": self.turn_id,
            "query": self.query,
            "passed": self.passed,
            "checks": self.checks,
            "outcome": {
                "status_code": self.outcome.status_code,
                "body": self.outcome.body,
                "error": self.outcome.error,
            },
        }


@dataclass(frozen=True, slots=True)
class ApiChatScenarioEvaluationResult:
    scenario_id: str
    description: str
    conversation_id: str
    passed: bool
    turn_results: tuple[ApiChatTurnEvaluationResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "description": self.description,
            "conversation_id": self.conversation_id,
            "passed": self.passed,
            "turn_results": [item.to_dict() for item in self.turn_results],
        }


def contains_all_terms(
    text: str,
    terms: tuple[str, ...],
) -> bool:
    return all(term in text for term in terms)


def evaluate_api_chat_turn(
    *,
    case: ApiChatTurnCase,
    outcome: ApiChatHttpOutcome,
) -> ApiChatTurnEvaluationResult:
    body = outcome.body

    query_route = body.get("query_route", {})
    if not isinstance(query_route, dict):
        query_route = {}

    rewrite = body.get("conversation_rewrite", {})
    if not isinstance(rewrite, dict):
        rewrite = {}

    final_answer = str(body.get("final_answer", ""))

    checks = {
        "http_status_200": outcome.status_code == 200,
        "no_runtime_error": outcome.error is None,
        "status_matches": str(body.get("status", "")) == case.expected_status,
        "route_type_matches": str(query_route.get("route_type", "")) == case.expected_route_type,
        "used_history_matches": bool(rewrite.get("used_history", False))
        is case.expected_used_history,
        "standalone_query_matches": str(body.get("standalone_query", ""))
        == case.expected_standalone_query,
        "conversation_id_present": str(body.get("conversation_id", "")).startswith("conv_"),
        "turn_id_present": str(body.get("turn_id", "")).startswith("turn_"),
        "answer_terms_present": contains_all_terms(
            final_answer,
            case.expected_answer_terms,
        ),
    }

    return ApiChatTurnEvaluationResult(
        turn_id=case.turn_id,
        query=case.query,
        passed=all(checks.values()),
        checks=checks,
        outcome=outcome,
    )
