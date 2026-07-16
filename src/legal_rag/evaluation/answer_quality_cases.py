from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ApiAnswerQualityCase:
    case_id: str
    query: str
    expected_status: str
    expected_route_type: str
    expected_terms: tuple[str, ...]
    forbidden_terms: tuple[str, ...]
    min_used_citations: int
    require_disclaimer: bool
    require_direct_answer: bool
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


def api_answer_quality_case_from_dict(
    payload: dict[str, Any],
) -> ApiAnswerQualityCase:
    return ApiAnswerQualityCase(
        case_id=str(payload["case_id"]),
        query=str(payload["query"]),
        expected_status=str(payload["expected_status"]),
        expected_route_type=str(payload["expected_route_type"]),
        expected_terms=_tuple_of_strings(payload.get("expected_terms", [])),
        forbidden_terms=_tuple_of_strings(payload.get("forbidden_terms", [])),
        min_used_citations=int(payload.get("min_used_citations", 0)),
        require_disclaimer=bool(payload.get("require_disclaimer", True)),
        require_direct_answer=bool(payload.get("require_direct_answer", True)),
        partition=str(payload.get("partition", "current_core")),
        statuses=_tuple_of_strings(payload.get("statuses", ["effective"])),
    )


def load_api_answer_quality_cases(
    path: Path,
) -> tuple[ApiAnswerQualityCase, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"答案质量评测集不存在：{path}")

    cases: list[ApiAnswerQualityCase] = []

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

        cases.append(api_answer_quality_case_from_dict(payload))

    if not cases:
        raise ValueError("答案质量评测集为空")

    return tuple(cases)
