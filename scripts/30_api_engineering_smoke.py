from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib import error, request

from legal_rag.core.config import PROJECT_ROOT


@dataclass(frozen=True, slots=True)
class HttpResult:
    status_code: int
    headers: dict[str, str]
    body: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FastAPI 工程化能力 smoke test")

    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "api_engineering_smoke_report.json"),
    )

    return parser.parse_args()


def parse_body(
    raw: bytes,
) -> dict[str, Any]:
    text = raw.decode("utf-8")

    if not text:
        return {}

    return json.loads(text)


def get_json(
    url: str,
    *,
    request_id: str,
    timeout: int = 900,
) -> HttpResult:
    req = request.Request(
        url,
        headers={
            "X-Request-ID": request_id,
        },
        method="GET",
    )

    try:
        with request.urlopen(
            req,
            timeout=timeout,
        ) as response:
            return HttpResult(
                status_code=response.status,
                headers=dict(response.headers),
                body=parse_body(response.read()),
            )

    except error.HTTPError as exc:
        return HttpResult(
            status_code=exc.code,
            headers=dict(exc.headers),
            body=parse_body(exc.read()),
        )


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    request_id: str,
    timeout: int = 900,
) -> HttpResult:
    data = json.dumps(
        payload,
        ensure_ascii=False,
    ).encode("utf-8")

    req = request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
            "X-Request-ID": request_id,
        },
        method="POST",
    )

    try:
        with request.urlopen(
            req,
            timeout=timeout,
        ) as response:
            return HttpResult(
                status_code=response.status,
                headers=dict(response.headers),
                body=parse_body(response.read()),
            )

    except error.HTTPError as exc:
        return HttpResult(
            status_code=exc.code,
            headers=dict(exc.headers),
            body=parse_body(exc.read()),
        )


def header_request_id(
    result: HttpResult,
) -> str | None:
    return result.headers.get("X-Request-ID") or result.headers.get("x-request-id")


def main() -> None:
    args = parse_args()

    base_url = args.base_url.rstrip("/")

    health = get_json(
        f"{base_url}/health",
        request_id="stage-9b-health",
    )

    ready = get_json(
        f"{base_url}/ready",
        request_id="stage-9b-ready",
    )

    search = post_json(
        f"{base_url}/search",
        {
            "query": "劳动合同试用期最长多久",
            "partition": "current_core",
            "statuses": ["effective"],
        },
        request_id="stage-9b-search",
    )

    legal_answer = post_json(
        f"{base_url}/answer",
        {
            "query": "劳动合同试用期最长多久",
            "partition": "current_core",
            "statuses": ["effective"],
        },
        request_id="stage-9b-answer",
    )

    off_topic_answer = post_json(
        f"{base_url}/answer",
        {
            "query": "今天北京天气怎么样",
            "partition": "current_core",
            "statuses": ["effective"],
        },
        request_id="stage-9b-off-topic",
    )

    validation_error = post_json(
        f"{base_url}/search",
        {
            "query": "   ",
            "partition": "current_core",
            "statuses": ["effective"],
        },
        request_id="stage-9b-validation",
    )

    checks = {
        "health_status_200": health.status_code == 200,
        "health_ready_field_exists": ("ready" in health.body),
        "ready_status_200": ready.status_code == 200,
        "request_id_echo_health": (header_request_id(health) == "stage-9b-health"),
        "request_id_echo_search": (header_request_id(search) == "stage-9b-search"),
        "search_passed": (search.body.get("passed") is True),
        "search_counts_match": (
            search.body.get("retrieved_document_count") == 8
            and search.body.get("reranked_document_count") == 5
            and search.body.get("context_evidence_count") == 5
        ),
        "legal_answer_answered": (legal_answer.body.get("status") == "answered"),
        "legal_answer_passed": (legal_answer.body.get("passed") is True),
        "off_topic_refused": (off_topic_answer.body.get("status") == "refused"),
        "off_topic_passed": (off_topic_answer.body.get("passed") is True),
        "validation_error_422": (validation_error.status_code == 422),
        "validation_error_payload_shape": (
            validation_error.body.get("code") == "validation_error"
            and validation_error.body.get("request_id") == "stage-9b-validation"
        ),
    }

    passed = all(checks.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "base_url": base_url,
        "health": {
            "status_code": health.status_code,
            "headers": health.headers,
            "body": health.body,
        },
        "ready": {
            "status_code": ready.status_code,
            "headers": ready.headers,
            "body": ready.body,
        },
        "search": {
            "status_code": search.status_code,
            "headers": search.headers,
            "body": search.body,
        },
        "legal_answer": {
            "status_code": legal_answer.status_code,
            "headers": legal_answer.headers,
            "body": legal_answer.body,
        },
        "off_topic_answer": {
            "status_code": off_topic_answer.status_code,
            "headers": off_topic_answer.headers,
            "body": off_topic_answer.body,
        },
        "validation_error": {
            "status_code": validation_error.status_code,
            "headers": validation_error.headers,
            "body": validation_error.body,
        },
        "checks": checks,
        "passed": passed,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== API Engineering Smoke =====")
    print("base_url:", base_url)

    for name, value in checks.items():
        print(f"{name}: {value}")

    print("passed:", passed)
    print("\n报告文件：", args.output.resolve(), sep="")

    if not passed:
        raise SystemExit("\nFAIL：API 工程化 smoke test 未通过。")

    print("\nPASS：API 工程化增强 smoke 测试通过。")


if __name__ == "__main__":
    main()
