from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib import request

from legal_rag.core.config import PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FastAPI endpoint smoke test")

    parser.add_argument(
        "--base-url",
        type=str,
        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "api_endpoint_smoke_report.json"),
    )

    return parser.parse_args()


def get_json(
    url: str,
    *,
    timeout: int = 600,
) -> dict[str, Any]:
    with request.urlopen(
        url,
        timeout=timeout,
    ) as response:
        body = response.read().decode("utf-8")

    return json.loads(body)


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: int = 600,
) -> dict[str, Any]:
    data = json.dumps(
        payload,
        ensure_ascii=False,
    ).encode("utf-8")

    req = request.Request(
        url,
        data=data,
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    with request.urlopen(
        req,
        timeout=timeout,
    ) as response:
        body = response.read().decode("utf-8")

    return json.loads(body)


def main() -> None:
    args = parse_args()

    base_url = args.base_url.rstrip("/")

    health = get_json(f"{base_url}/health")

    search = post_json(
        f"{base_url}/search",
        {
            "query": "劳动合同试用期最长多久",
            "partition": "current_core",
            "statuses": ["effective"],
        },
    )

    legal_answer = post_json(
        f"{base_url}/answer",
        {
            "query": "劳动合同试用期最长多久",
            "partition": "current_core",
            "statuses": ["effective"],
        },
    )

    off_topic_answer = post_json(
        f"{base_url}/answer",
        {
            "query": "今天北京天气怎么样",
            "partition": "current_core",
            "statuses": ["effective"],
        },
    )

    checks = {
        "health_ok": health.get("status") == "ok",
        "search_passed": search.get("passed") is True,
        "search_counts_match": (
            search.get("retrieved_document_count") == 8
            and search.get("reranked_document_count") == 5
            and search.get("context_evidence_count") == 5
        ),
        "legal_answer_passed": (legal_answer.get("passed") is True),
        "legal_answer_answered": (legal_answer.get("status") == "answered"),
        "legal_answer_has_citations": bool(
            legal_answer.get("citation_validation", {}).get("used_citations", [])
        ),
        "off_topic_refused": (off_topic_answer.get("status") == "refused"),
        "off_topic_passed": (off_topic_answer.get("passed") is True),
    }

    passed = all(checks.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "base_url": base_url,
        "health": health,
        "search": search,
        "legal_answer": legal_answer,
        "off_topic_answer": off_topic_answer,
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

    print("\n===== API Endpoint Smoke =====")
    print("base_url:", base_url)

    for name, value in checks.items():
        print(f"{name}: {value}")

    print("passed:", passed)
    print("\n报告文件：", args.output.resolve(), sep="")

    if not passed:
        raise SystemExit("\nFAIL：API endpoint smoke test 未通过。")

    print("\nPASS：FastAPI 服务接口 smoke 测试通过。")


if __name__ == "__main__":
    main()
