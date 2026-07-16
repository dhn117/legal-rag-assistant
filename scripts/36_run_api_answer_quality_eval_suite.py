from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib import error, request

from legal_rag.core.config import PROJECT_ROOT
from legal_rag.evaluation import (
    ApiAnswerQualityOutcome,
    evaluate_api_answer_quality_case,
    load_api_answer_quality_cases,
)

CRITICAL_CHECK_NAMES = (
    "http_status_ok",
    "no_runtime_error",
    "status_matches",
    "route_type_matches",
    "expected_terms_present",
    "forbidden_terms_absent",
    "used_citation_count_ok",
    "invalid_citations_empty",
    "citation_marker_present",
    "disclaimer_ok",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 FastAPI 答案质量评测集")

    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--cases",
        type=Path,
        default=PROJECT_ROOT / "data" / "evaluation" / "api_answer_quality_eval_cases.jsonl",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "reports" / "api_answer_quality_eval_suite_report.json",
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=900,
    )

    parser.add_argument(
        "--min-score",
        type=float,
        default=0.9,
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
) -> ApiAnswerQualityOutcome:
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
            return ApiAnswerQualityOutcome(
                status_code=response.status,
                body=parse_response_body(response.read()),
            )

    except error.HTTPError as exc:
        return ApiAnswerQualityOutcome(
            status_code=exc.code,
            body=parse_response_body(exc.read()),
            error=str(exc),
        )

    except Exception as exc:
        return ApiAnswerQualityOutcome(
            status_code=0,
            body={},
            error=str(exc),
        )


def critical_checks_passed(
    checks: dict[str, bool],
) -> bool:
    return all(checks.get(name) is True for name in CRITICAL_CHECK_NAMES)


def main() -> None:
    args = parse_args()

    cases = load_api_answer_quality_cases(args.cases)

    results = []

    for index, case in enumerate(cases, start=1):
        print(f"\n[{index}/{len(cases)}] {case.case_id}: {case.query}")

        outcome = post_json(
            url=f"{args.base_url.rstrip('/')}/answer",
            payload=case.to_payload(),
            timeout=args.timeout,
        )

        result = evaluate_api_answer_quality_case(
            case=case,
            outcome=outcome,
        )

        failed_checks = [name for name, passed in result.checks.items() if passed is not True]

        print("http_status:", outcome.status_code)
        print("answer_status:", outcome.body.get("status"))
        print("score:", result.score)
        print("passed:", result.passed)
        print("critical_passed:", critical_checks_passed(result.checks))
        print("failed_checks:", failed_checks)

        if outcome.error:
            print("error:", outcome.error)

        results.append(result)

    case_count = len(results)
    passed_case_count = sum(1 for item in results if item.passed)

    average_score = sum(item.score for item in results) / case_count if case_count else 0.0

    score_passed = average_score >= args.min_score

    critical_failed_cases = [
        item.case_id for item in results if not critical_checks_passed(item.checks)
    ]

    quality_warning_cases = [
        item.case_id for item in results if not item.passed and critical_checks_passed(item.checks)
    ]

    report_passed = score_passed and not critical_failed_cases

    report: dict[str, Any] = {
        "schema_version": "1.1",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "cases_path": str(args.cases.resolve()),
        "case_count": case_count,
        "passed_case_count": passed_case_count,
        "failed_case_count": case_count - passed_case_count,
        "failed_cases": [item.case_id for item in results if not item.passed],
        "critical_check_names": list(CRITICAL_CHECK_NAMES),
        "critical_failed_cases": critical_failed_cases,
        "quality_warning_cases": quality_warning_cases,
        "average_score": average_score,
        "min_score": args.min_score,
        "score_passed": score_passed,
        "results": [item.to_dict() for item in results],
        "passed": report_passed,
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

    print("\n===== API Answer Quality Evaluation Suite =====")
    print("case_count:", report["case_count"])
    print("passed_case_count:", report["passed_case_count"])
    print("failed_case_count:", report["failed_case_count"])
    print("average_score:", report["average_score"])
    print("min_score:", report["min_score"])
    print("score_passed:", report["score_passed"])
    print("critical_failed_cases:", report["critical_failed_cases"])
    print("quality_warning_cases:", report["quality_warning_cases"])
    print("failed_cases:", report["failed_cases"])
    print("passed:", report["passed"])
    print("\n报告文件：", args.output.resolve(), sep="")

    if not report["passed"]:
        raise SystemExit("\nFAIL：API 答案质量评测集未通过硬性质量门槛。")

    print("\nPASS：API 答案质量评测集通过硬性质量门槛。")


if __name__ == "__main__":
    main()
