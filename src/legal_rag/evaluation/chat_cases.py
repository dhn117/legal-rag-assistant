from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class ApiChatTurnCase:
    turn_id: str
    query: str
    expected_status: str
    expected_route_type: str
    expected_used_history: bool
    expected_standalone_query: str
    expected_answer_terms: tuple[str, ...]

    def to_payload(
        self,
        *,
        conversation_id: str | None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": self.query,
            "partition": "current_core",
            "statuses": ["effective"],
        }

        if conversation_id:
            payload["conversation_id"] = conversation_id

        return payload


@dataclass(frozen=True, slots=True)
class ApiChatEvaluationCase:
    scenario_id: str
    description: str
    turns: tuple[ApiChatTurnCase, ...]


def _tuple_of_strings(value: object) -> tuple[str, ...]:
    if value is None:
        return ()

    if not isinstance(value, list):
        raise ValueError("字段必须是字符串列表")

    return tuple(str(item) for item in value)


def chat_turn_case_from_dict(
    payload: dict[str, Any],
) -> ApiChatTurnCase:
    return ApiChatTurnCase(
        turn_id=str(payload["turn_id"]),
        query=str(payload["query"]),
        expected_status=str(payload["expected_status"]),
        expected_route_type=str(payload["expected_route_type"]),
        expected_used_history=bool(payload["expected_used_history"]),
        expected_standalone_query=str(payload["expected_standalone_query"]),
        expected_answer_terms=_tuple_of_strings(payload.get("expected_answer_terms", [])),
    )


def chat_evaluation_case_from_dict(
    payload: dict[str, Any],
) -> ApiChatEvaluationCase:
    turns_payload = payload.get("turns", [])

    if not isinstance(turns_payload, list) or not turns_payload:
        raise ValueError("turns 必须是非空列表")

    turns: list[ApiChatTurnCase] = []

    for turn_payload in turns_payload:
        if not isinstance(turn_payload, dict):
            raise ValueError("turns 中每个元素必须是 JSON object")

        turns.append(chat_turn_case_from_dict(turn_payload))

    return ApiChatEvaluationCase(
        scenario_id=str(payload["scenario_id"]),
        description=str(payload.get("description", "")),
        turns=tuple(turns),
    )


def load_api_chat_evaluation_cases(
    path: Path,
) -> tuple[ApiChatEvaluationCase, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"多轮对话评测集不存在：{path}")

    cases: list[ApiChatEvaluationCase] = []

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

        cases.append(chat_evaluation_case_from_dict(payload))

    if not cases:
        raise ValueError("多轮对话评测集为空")

    return tuple(cases)
