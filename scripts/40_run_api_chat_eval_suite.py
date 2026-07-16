from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib import error, request

from legal_rag.core.config import PROJECT_ROOT
from legal_rag.evaluation import (
    ApiChatHttpOutcome,
    ApiChatScenarioEvaluationResult,
    evaluate_api_chat_turn,
    load_api_chat_evaluation_cases,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行 FastAPI 多轮对话固定评测集")

    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
    )

    parser.add_argument(
        "--cases",
        type=Path,
        default=PROJECT_ROOT / "data/evaluation/api_chat_eval_cases.jsonl",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data/reports/api_chat_eval_suite_report.json",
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
) -> ApiChatHttpOutcome:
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
            return ApiChatHttpOutcome(
                status_code=response.status,
                body=parse_response_body(response.read()),
            )

    except error.HTTPError as exc:
        return ApiChatHttpOutcome(
            status_code=exc.code,
            body=parse_response_body(exc.read()),
            error=str(exc),
        )

    except Exception as exc:
        return ApiChatHttpOutcome(
            status_code=0,
            body={},
            error=str(exc),
        )


def main() -> None:
    args = parse_args()
    cases = load_api_chat_evaluation_cases(args.cases)

    scenario_results: list[ApiChatScenarioEvaluationResult] = []

    for scenario_index, scenario in enumerate(cases, start=1):
        print(f"\n[{scenario_index}/{len(cases)}] {scenario.scenario_id}: {scenario.description}")

        conversation_id: str | None = None
        turn_results = []

        for turn_index, turn_case in enumerate(scenario.turns, start=1):
            payload = turn_case.to_payload(conversation_id=conversation_id)

            outcome = post_json(
                url=f"{args.base_url.rstrip('/')}/chat",
                payload=payload,
                timeout=args.timeout,
            )

            if conversation_id is None and outcome.body.get("conversation_id"):
                conversation_id = str(outcome.body["conversation_id"])

            result = evaluate_api_chat_turn(
                case=turn_case,
                outcome=outcome,
            )

            failed_checks = [name for name, passed in result.checks.items() if passed is not True]

            print(f"  turn {turn_index} / {turn_case.turn_id}: {turn_case.query}")
            print("    http_status:", outcome.status_code)
            print("    status:", outcome.body.get("status"))
            print(
                "    used_history:",
                outcome.body.get("conversation_rewrite", {}).get("used_history"),
            )
            print("    standalone_query:", outcome.body.get("standalone_query"))
            print("    passed:", result.passed)
            print("    failed_checks:", failed_checks)

            if outcome.error:
                print("    error:", outcome.error)

            turn_results.append(result)

        scenario_result = ApiChatScenarioEvaluationResult(
            scenario_id=scenario.scenario_id,
            description=scenario.description,
            conversation_id=conversation_id or "",
            passed=all(item.passed for item in turn_results),
            turn_results=tuple(turn_results),
        )

        scenario_results.append(scenario_result)

    scenario_count = len(scenario_results)
    passed_scenario_count = sum(1 for item in scenario_results if item.passed)
    turn_count = sum(len(item.turn_results) for item in scenario_results)
    passed_turn_count = sum(
        1 for scenario in scenario_results for item in scenario.turn_results if item.passed
    )

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "cases_path": str(args.cases.resolve()),
        "scenario_count": scenario_count,
        "passed_scenario_count": passed_scenario_count,
        "failed_scenario_count": scenario_count - passed_scenario_count,
        "turn_count": turn_count,
        "passed_turn_count": passed_turn_count,
        "failed_turn_count": turn_count - passed_turn_count,
        "failed_scenarios": [item.scenario_id for item in scenario_results if not item.passed],
        "results": [item.to_dict() for item in scenario_results],
        "passed": (scenario_count == passed_scenario_count and turn_count == passed_turn_count),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== API Chat Evaluation Suite =====")
    print("scenario_count:", report["scenario_count"])
    print("passed_scenario_count:", report["passed_scenario_count"])
    print("failed_scenario_count:", report["failed_scenario_count"])
    print("turn_count:", report["turn_count"])
    print("passed_turn_count:", report["passed_turn_count"])
    print("failed_turn_count:", report["failed_turn_count"])
    print("failed_scenarios:", report["failed_scenarios"])
    print("passed:", report["passed"])
    print("\n报告文件：", args.output.resolve(), sep="")

    if not report["passed"]:
        raise SystemExit("\nFAIL：API 多轮对话固定评测集未通过。")

    print("\nPASS：API 多轮对话固定评测集全部通过。")


if __name__ == "__main__":
    main()
