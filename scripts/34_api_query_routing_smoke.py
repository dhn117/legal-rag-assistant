from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib import error, request

from legal_rag.core.config import PROJECT_ROOT


@dataclass(frozen=True, slots=True)
class HttpResult:
    status_code: int
    body: dict[str, Any]


def parse_body(raw: bytes) -> dict[str, Any]:
    text = raw.decode("utf-8")

    if not text:
        return {}

    return json.loads(text)


def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: int = 900,
) -> HttpResult:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    req = request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=timeout) as response:
            return HttpResult(
                status_code=response.status,
                body=parse_body(response.read()),
            )

    except error.HTTPError as exc:
        return HttpResult(
            status_code=exc.code,
            body=parse_body(exc.read()),
        )


def main() -> None:
    base_url = "http://127.0.0.1:8000"

    search_probation = post_json(
        f"{base_url}/search",
        {
            "query": "试用期最长多久",
            "partition": "current_core",
            "statuses": ["effective"],
        },
    )

    answer_probation = post_json(
        f"{base_url}/answer",
        {
            "query": "试用期最长多久",
            "partition": "current_core",
            "statuses": ["effective"],
        },
    )

    answer_weather = post_json(
        f"{base_url}/answer",
        {
            "query": "今天北京天气怎么样",
            "partition": "current_core",
            "statuses": ["effective"],
        },
    )

    answer_local = post_json(
        f"{base_url}/answer",
        {
            "query": "北京劳动合同试用期有什么地方规定",
            "partition": "current_core",
            "statuses": ["effective"],
        },
    )

    answer_history = post_json(
        f"{base_url}/answer",
        {
            "query": "劳动合同法修改前试用期怎么规定",
            "partition": "current_core",
            "statuses": ["effective"],
        },
    )

    checks = {
        "search_status_200": search_probation.status_code == 200,
        "search_route_current_core": (
            search_probation.body.get("query_route", {}).get("route_type") == "current_core"
        ),
        "search_rewritten_query_used": (
            "劳动合同" in search_probation.body.get("retrieval_query", "")
        ),
        "answer_status_200": answer_probation.status_code == 200,
        "answer_route_current_core": (
            answer_probation.body.get("query_route", {}).get("route_type") == "current_core"
        ),
        "answer_passed": answer_probation.body.get("passed") is True,
        "weather_refused": answer_weather.body.get("status") == "refused",
        "weather_route_off_topic": (
            answer_weather.body.get("query_route", {}).get("route_type") == "off_topic"
        ),
        "local_refused": answer_local.body.get("status") == "refused",
        "local_route_unsupported": (
            answer_local.body.get("query_route", {}).get("route_type") == "unsupported_local"
        ),
        "history_refused": answer_history.body.get("status") == "refused",
        "history_route_unsupported": (
            answer_history.body.get("query_route", {}).get("route_type") == "unsupported_history"
        ),
    }

    passed = all(checks.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "search_probation": search_probation.body,
        "answer_probation": answer_probation.body,
        "answer_weather": answer_weather.body,
        "answer_local": answer_local.body,
        "answer_history": answer_history.body,
        "checks": checks,
        "passed": passed,
    }

    output = PROJECT_ROOT / "data/reports/api_query_routing_smoke_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== API Query Routing Smoke =====")
    for name, value in checks.items():
        print(f"{name}: {value}")
    print("passed:", passed)
    print("\n报告文件：", output.resolve(), sep="")

    if not passed:
        raise SystemExit("\nFAIL：API 查询路由接入 smoke 未通过。")

    print("\nPASS：API 查询路由接入 smoke 通过。")


if __name__ == "__main__":
    main()
