from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ApiRoutingEvaluationCase:
    case_id: str
    query: str
    expected_http_status: int
    expected_answer_status: str
    expected_route_type: str
    expected_supported: bool
    expected_retrieval_query_terms: tuple[str, ...]
    expected_answer_terms: tuple[str, ...]
    expected_refusal_terms: tuple[str, ...]
    partition: str
    statuses: tuple[str, ...]

    def to_payload(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "partition": self.partition,
            "statuses": list(self.statuses),
        }


def _tuple_of_strings(value: object) -> tuple[str, ...]:
    if value is None:
        return ()

    if not isinstance(value, list):
        raise ValueError("字段必须是字符串列表")

    return tuple(str(item) for item in value)


def api_routing_case_from_dict(
    payload: dict[str, Any],
) -> ApiRoutingEvaluationCase:
    return ApiRoutingEvaluationCase(
        case_id=str(payload["case_id"]),
        query=str(payload["query"]),
        expected_http_status=int(payload.get("expected_http_status", 200)),
        expected_answer_status=str(payload["expected_answer_status"]),
        expected_route_type=str(payload["expected_route_type"]),
        expected_supported=bool(payload["expected_supported"]),
        expected_retrieval_query_terms=_tuple_of_strings(
            payload.get("expected_retrieval_query_terms", [])
        ),
        expected_answer_terms=_tuple_of_strings(payload.get("expected_answer_terms", [])),
        expected_refusal_terms=_tuple_of_strings(payload.get("expected_refusal_terms", [])),
        partition=str(payload.get("partition", "current_core")),
        statuses=_tuple_of_strings(payload.get("statuses", ["effective"])),
    )


def load_api_routing_evaluation_cases(
    path: Path,
) -> tuple[ApiRoutingEvaluationCase, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"API 查询路由评测集不存在：{path}")

    cases: list[ApiRoutingEvaluationCase] = []

    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()

        if not line:
            continue

        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"第 {line_number} 行不是合法 JSON") from exc

        if not isinstance(payload, dict):
            raise ValueError(f"第 {line_number} 行必须是 JSON object")

        cases.append(api_routing_case_from_dict(payload))

    if not cases:
        raise ValueError("API 查询路由评测集为空")

    return tuple(cases)
