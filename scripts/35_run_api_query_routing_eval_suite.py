from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib import error, request

from legal_rag.core.config import PROJECT_ROOT
from legal_rag.evaluation import (
    ApiRoutingHttpOutcome,
    evaluate_api_routing_case,
    load_api_routing_evaluation_cases,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 FastAPI 查询路由固定评测集")

    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--cases",
        type=Path,
        default=PROJECT_ROOT / "data" / "evaluation" / "api_query_routing_eval_cases.jsonl",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "reports" / "api_query_routing_eval_suite_report.json",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=900,
    )

    return parser.parse_args()


def parse_response_body(raw: bytes) -> dict[str, Any]:
    text = raw.decode("utf-8")

    if not text.strip():
        return {}

    payload = json.loads(text)

    if not isinstance(payload, dict):
        return {"raw": payload}

    return payload


def post_json(
    *,
    url: str,
    payload: dict[str, Any],
    timeout: int,
) -> ApiRoutingHttpOutcome:
    data = json.dumps(
        payload,
        ensure_ascii=False,
    ).encode("utf-8")

    req = request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=timeout) as response:
            return ApiRoutingHttpOutcome(
                status_code=response.status,
                body=parse_response_body(response.read()),
            )

    except error.HTTPError as exc:
        return ApiRoutingHttpOutcome(
            status_code=exc.code,
            body=parse_response_body(exc.read()),
            error=str(exc),
        )

    except Exception as exc:
        return ApiRoutingHttpOutcome(
            status_code=0,
            body={},
            error=str(exc),
        )


def main() -> None:
    args = parse_args()

    cases = load_api_routing_evaluation_cases(args.cases)

    results = []

    for index, case in enumerate(cases, start=1):
        print(f"\n[{index}/{len(cases)}] {case.case_id}: {case.query}")

        outcome = post_json(
            url=f"{args.base_url.rstrip('/')}/answer",
            payload=case.to_payload(),
            timeout=args.timeout,
        )

        result = evaluate_api_routing_case(
            case=case,
            outcome=outcome,
        )

        failed_checks = [name for name, passed in result.checks.items() if passed is not True]

        print("http_status:", outcome.status_code)
        print("answer_status:", outcome.body.get("status"))
        print(
            "route_type:",
            outcome.body.get("query_route", {}).get("route_type")
            if isinstance(outcome.body.get("query_route", {}), dict)
            else None,
        )
        print("passed:", result.passed)
        print("failed_checks:", failed_checks)

        if outcome.error:
            print("error:", outcome.error)

        results.append(result)

    passed_case_count = sum(1 for item in results if item.passed)
    case_count = len(results)

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "cases_path": str(args.cases.resolve()),
        "case_count": case_count,
        "passed_case_count": passed_case_count,
        "failed_case_count": case_count - passed_case_count,
        "failed_cases": [item.case_id for item in results if not item.passed],
        "pass_rate": passed_case_count / case_count if case_count else 0.0,
        "results": [item.to_dict() for item in results],
        "passed": passed_case_count == case_count,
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

    print("\n===== API Query Routing Evaluation Suite =====")
    print("case_count:", report["case_count"])
    print("passed_case_count:", report["passed_case_count"])
    print("failed_case_count:", report["failed_case_count"])
    print("pass_rate:", report["pass_rate"])
    print("failed_cases:", report["failed_cases"])
    print("passed:", report["passed"])
    print("\n报告文件：", args.output.resolve(), sep="")

    if not report["passed"]:
        raise SystemExit("\nFAIL：API 查询路由固定评测集未全部通过。")

    print("\nPASS：API 查询路由固定评测集全部通过。")


if __name__ == "__main__":
    main()
