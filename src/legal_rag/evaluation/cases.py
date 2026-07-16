from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

ExpectedStatus = Literal[
    "answered",
    "refused",
]


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """单条 RAG 评测用例。"""

    case_id: str
    query: str
    partition: str
    statuses: tuple[str, ...]
    expected_status: ExpectedStatus
    expected_refusal: bool
    expected_evidence_titles_any: tuple[str, ...]
    expected_evidence_articles_any: tuple[str, ...]
    expected_answer_terms_any: tuple[str, ...]
    citation_required: bool
    min_retrieved_count: int
    min_reranked_count: int
    min_context_evidence_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "query": self.query,
            "partition": self.partition,
            "statuses": list(self.statuses),
            "expected_status": self.expected_status,
            "expected_refusal": self.expected_refusal,
            "expected_evidence_titles_any": list(self.expected_evidence_titles_any),
            "expected_evidence_articles_any": list(self.expected_evidence_articles_any),
            "expected_answer_terms_any": list(self.expected_answer_terms_any),
            "citation_required": self.citation_required,
            "min_retrieved_count": self.min_retrieved_count,
            "min_reranked_count": self.min_reranked_count,
            "min_context_evidence_count": (self.min_context_evidence_count),
        }


def _required_string(
    payload: dict[str, Any],
    key: str,
) -> str:
    value = payload.get(key)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} 必须是非空字符串")

    return value.strip()


def _string_tuple(
    value: Any,
) -> tuple[str, ...]:
    if value is None:
        return ()

    if not isinstance(value, list):
        raise ValueError("列表字段必须是 list[str]")

    result: list[str] = []

    for item in value:
        if not isinstance(item, str):
            raise ValueError("列表字段只能包含字符串")

        normalized = item.strip()

        if normalized:
            result.append(normalized)

    return tuple(result)


def _required_int(
    payload: dict[str, Any],
    key: str,
) -> int:
    value = payload.get(key)

    if not isinstance(value, int):
        raise ValueError(f"{key} 必须是 int")

    if value < 0:
        raise ValueError(f"{key} 不能小于 0")

    return value


def _expected_status(
    value: str,
) -> ExpectedStatus:
    if value == "answered":
        return "answered"

    if value == "refused":
        return "refused"

    raise ValueError("expected_status 必须是 answered/refused")


def evaluation_case_from_dict(
    payload: dict[str, Any],
) -> EvaluationCase:
    expected_refusal = payload.get("expected_refusal")

    citation_required = payload.get("citation_required")

    if not isinstance(expected_refusal, bool):
        raise ValueError("expected_refusal 必须是 bool")

    if not isinstance(citation_required, bool):
        raise ValueError("citation_required 必须是 bool")

    return EvaluationCase(
        case_id=_required_string(
            payload,
            "case_id",
        ),
        query=_required_string(
            payload,
            "query",
        ),
        partition=_required_string(
            payload,
            "partition",
        ),
        statuses=_string_tuple(payload.get("statuses")) or ("effective",),
        expected_status=_expected_status(
            _required_string(
                payload,
                "expected_status",
            )
        ),
        expected_refusal=expected_refusal,
        expected_evidence_titles_any=_string_tuple(payload.get("expected_evidence_titles_any")),
        expected_evidence_articles_any=_string_tuple(payload.get("expected_evidence_articles_any")),
        expected_answer_terms_any=_string_tuple(payload.get("expected_answer_terms_any")),
        citation_required=citation_required,
        min_retrieved_count=_required_int(
            payload,
            "min_retrieved_count",
        ),
        min_reranked_count=_required_int(
            payload,
            "min_reranked_count",
        ),
        min_context_evidence_count=_required_int(
            payload,
            "min_context_evidence_count",
        ),
    )


def load_evaluation_cases(
    path: Path,
) -> tuple[EvaluationCase, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"评测集不存在：{path}")

    cases: list[EvaluationCase] = []

    for line_no, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        normalized = line.strip()

        if not normalized:
            continue

        try:
            payload = json.loads(normalized)

        except json.JSONDecodeError as exc:
            raise ValueError(f"第 {line_no} 行不是合法 JSON") from exc

        if not isinstance(payload, dict):
            raise ValueError(f"第 {line_no} 行必须是 JSON object")

        cases.append(evaluation_case_from_dict(payload))

    if not cases:
        raise ValueError("评测集不能为空")

    return tuple(cases)
