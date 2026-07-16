from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib import error, request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_JSON = PROJECT_ROOT / "data/reports/final_acceptance_report.json"
REPORT_MD = PROJECT_ROOT / "data/reports/final_acceptance_report.md"


@dataclass(frozen=True, slots=True)
class HttpResult:
    name: str
    status_code: int
    body: dict[str, Any]
    checks: dict[str, bool]
    error: str | None = None

    @property
    def passed(self) -> bool:
        return all(self.checks.values()) and self.error is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status_code": self.status_code,
            "passed": self.passed,
            "checks": self.checks,
            "body": self.body,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class CommandResult:
    name: str
    command: list[str]
    returncode: int
    duration_seconds: float
    output_tail: str
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.returncode == 0 and self.error is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "command": self.command,
            "returncode": self.returncode,
            "duration_seconds": self.duration_seconds,
            "passed": self.passed,
            "output_tail": self.output_tail,
            "error": self.error,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="运行法律 RAG 项目最终验收检查",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help="FastAPI 服务地址",
    )
    parser.add_argument(
        "--http-timeout",
        type=int,
        default=900,
        help="HTTP 请求超时时间，单位秒",
    )
    parser.add_argument(
        "--command-timeout",
        type=int,
        default=1800,
        help="子命令超时时间，单位秒",
    )
    parser.add_argument(
        "--skip-api-evals",
        action="store_true",
        help="跳过 API 评测脚本，只检查基础接口",
    )
    parser.add_argument(
        "--skip-code-quality",
        action="store_true",
        help="跳过 ruff/mypy/pytest 代码质量门禁",
    )
    return parser.parse_args()


def parse_json_body(raw: bytes) -> dict[str, Any]:
    text = raw.decode("utf-8")

    if not text.strip():
        return {}

    payload = json.loads(text)

    if isinstance(payload, dict):
        return payload

    return {"raw": payload}


def get_json(
    *,
    name: str,
    url: str,
    timeout: int,
) -> HttpResult:
    try:
        with request.urlopen(url, timeout=timeout) as response:
            body = parse_json_body(response.read())
            return HttpResult(
                name=name,
                status_code=response.status,
                body=body,
                checks={
                    "http_status_200": response.status == 200,
                },
            )

    except error.HTTPError as exc:
        return HttpResult(
            name=name,
            status_code=exc.code,
            body=parse_json_body(exc.read()),
            checks={
                "http_status_200": False,
            },
            error=str(exc),
        )

    except Exception as exc:
        return HttpResult(
            name=name,
            status_code=0,
            body={},
            checks={
                "http_status_200": False,
            },
            error=str(exc),
        )


def post_json(
    *,
    name: str,
    url: str,
    payload: dict[str, Any],
    timeout: int,
) -> HttpResult:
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
            body = parse_json_body(response.read())
            return HttpResult(
                name=name,
                status_code=response.status,
                body=body,
                checks={
                    "http_status_200": response.status == 200,
                },
            )

    except error.HTTPError as exc:
        return HttpResult(
            name=name,
            status_code=exc.code,
            body=parse_json_body(exc.read()),
            checks={
                "http_status_200": False,
            },
            error=str(exc),
        )

    except Exception as exc:
        return HttpResult(
            name=name,
            status_code=0,
            body={},
            checks={
                "http_status_200": False,
            },
            error=str(exc),
        )


def run_command(
    *,
    name: str,
    command: list[str],
    timeout: int,
) -> CommandResult:
    started = time.monotonic()

    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        duration = time.monotonic() - started
        output = completed.stdout or ""

        print(output)

        return CommandResult(
            name=name,
            command=command,
            returncode=completed.returncode,
            duration_seconds=duration,
            output_tail=output[-4000:],
        )

    except subprocess.TimeoutExpired as exc:
        duration = time.monotonic() - started
        output = exc.output if isinstance(exc.output, str) else ""

        return CommandResult(
            name=name,
            command=command,
            returncode=124,
            duration_seconds=duration,
            output_tail=output[-4000:],
            error=f"命令超时：{timeout} 秒",
        )


def check_readme() -> dict[str, Any]:
    path = PROJECT_ROOT / "README.md"
    text = path.read_text(encoding="utf-8") if path.is_file() else ""

    required_terms = [
        "法律领域多轮 RAG 智能问答系统",
        "核心能力",
        "技术栈",
        "项目结构",
        "数据分区设计",
        "RAG 流程",
        "多轮 /chat",
        "conversation_id",
        "standalone_query",
        "Elasticsearch",
        "BGE-M3",
        "BGE-Reranker",
        "Qwen2.5",
        "API 使用",
        "项目边界",
        "免责声明",
        "不构成正式法律意见",
    ]

    missing = [term for term in required_terms if term not in text]

    checks = {
        "readme_exists": path.is_file(),
        "readme_length_ok": len(text) > 3000,
        "required_terms_present": not missing,
        "docs_directory_absent": not (PROJECT_ROOT / "docs").exists(),
    }

    return {
        "name": "readme",
        "passed": all(checks.values()),
        "checks": checks,
        "missing_terms": missing,
        "length": len(text),
    }


def check_ready(
    *,
    base_url: str,
    timeout: int,
) -> HttpResult:
    result = get_json(
        name="ready_endpoint",
        url=f"{base_url}/ready",
        timeout=timeout,
    )

    checks = dict(result.checks)
    checks["ready_true"] = result.body.get("ready") is True

    return HttpResult(
        name=result.name,
        status_code=result.status_code,
        body=result.body,
        checks=checks,
        error=result.error,
    )


def check_search(
    *,
    base_url: str,
    timeout: int,
) -> HttpResult:
    result = post_json(
        name="search_endpoint",
        url=f"{base_url}/search",
        payload={
            "query": "劳动合同试用期最长多久",
            "partition": "current_core",
            "statuses": ["effective"],
        },
        timeout=timeout,
    )

    body = result.body
    route = body.get("query_route", {})
    if not isinstance(route, dict):
        route = {}

    checks = dict(result.checks)
    checks.update(
        {
            "route_current_core": route.get("route_type") == "current_core",
            "retrieved_document_count_ok": int(body.get("retrieved_document_count", 0) or 0) > 0,
            "reranked_document_count_ok": int(body.get("reranked_document_count", 0) or 0) > 0,
            "context_evidence_count_ok": int(body.get("context_evidence_count", 0) or 0) > 0,
            "evidence_non_empty": bool(body.get("evidence")),
        }
    )

    return HttpResult(
        name=result.name,
        status_code=result.status_code,
        body=result.body,
        checks=checks,
        error=result.error,
    )


def check_answer(
    *,
    base_url: str,
    timeout: int,
) -> HttpResult:
    result = post_json(
        name="answer_endpoint",
        url=f"{base_url}/answer",
        payload={
            "query": "劳动合同试用期最长多久",
            "partition": "current_core",
            "statuses": ["effective"],
        },
        timeout=timeout,
    )

    body = result.body
    route = body.get("query_route", {})
    if not isinstance(route, dict):
        route = {}

    citation_validation = body.get("citation_validation", {})
    if not isinstance(citation_validation, dict):
        citation_validation = {}

    final_answer = str(body.get("final_answer", ""))

    checks = dict(result.checks)
    checks.update(
        {
            "status_answered": body.get("status") == "answered",
            "route_current_core": route.get("route_type") == "current_core",
            "has_conclusion": "结论：" in final_answer,
            "has_legal_basis": "法律依据：" in final_answer,
            "has_disclaimer": "不构成正式法律意见" in final_answer,
            "has_citation": "[C" in final_answer,
            "citation_validation_passed": citation_validation.get("passed") is True,
            "answer_mentions_six_months": "六个月" in final_answer,
        }
    )

    return HttpResult(
        name=result.name,
        status_code=result.status_code,
        body=result.body,
        checks=checks,
        error=result.error,
    )


def check_chat(
    *,
    base_url: str,
    timeout: int,
) -> list[HttpResult]:
    turn1 = post_json(
        name="chat_turn1",
        url=f"{base_url}/chat",
        payload={
            "query": "劳动合同试用期最长多久",
            "partition": "current_core",
            "statuses": ["effective"],
        },
        timeout=timeout,
    )

    conversation_id = str(turn1.body.get("conversation_id", ""))
    turn1_answer = str(turn1.body.get("final_answer", ""))

    turn1_checks = dict(turn1.checks)
    turn1_checks.update(
        {
            "conversation_id_created": conversation_id.startswith("conv_"),
            "turn_id_created": str(turn1.body.get("turn_id", "")).startswith("turn_"),
            "status_answered": turn1.body.get("status") == "answered",
            "answer_mentions_six_months": "六个月" in turn1_answer,
        }
    )

    checked_turn1 = HttpResult(
        name=turn1.name,
        status_code=turn1.status_code,
        body=turn1.body,
        checks=turn1_checks,
        error=turn1.error,
    )

    if not conversation_id.startswith("conv_"):
        return [checked_turn1]

    turn2 = post_json(
        name="chat_turn2",
        url=f"{base_url}/chat",
        payload={
            "conversation_id": conversation_id,
            "query": "那不满三个月呢？",
            "partition": "current_core",
            "statuses": ["effective"],
        },
        timeout=timeout,
    )

    rewrite = turn2.body.get("conversation_rewrite", {})
    if not isinstance(rewrite, dict):
        rewrite = {}

    turn2_answer = str(turn2.body.get("final_answer", ""))
    expected_standalone = "劳动合同期限不满三个月可以约定试用期吗"

    turn2_checks = dict(turn2.checks)
    turn2_checks.update(
        {
            "same_conversation_id": turn2.body.get("conversation_id") == conversation_id,
            "used_history": rewrite.get("used_history") is True,
            "standalone_query_ok": turn2.body.get("standalone_query") == expected_standalone,
            "status_answered": turn2.body.get("status") == "answered",
            "answer_mentions_no_probation": "不得约定试用期" in turn2_answer,
        }
    )

    checked_turn2 = HttpResult(
        name=turn2.name,
        status_code=turn2.status_code,
        body=turn2.body,
        checks=turn2_checks,
        error=turn2.error,
    )

    return [checked_turn1, checked_turn2]


def build_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# 最终项目验收报告",
        "",
        f"- checked_at_utc: `{report['checked_at_utc']}`",
        f"- base_url: `{report['base_url']}`",
        f"- passed: `{report['passed']}`",
        "",
        "## 汇总",
        "",
        f"- README: `{report['readme']['passed']}`",
        f"- HTTP checks: `{report['http_passed']}`",
        f"- command checks: `{report['commands_passed']}`",
        "",
        "## HTTP 检查",
        "",
    ]

    for item in report["http_results"]:
        lines.append(
            f"- `{item['name']}`: passed=`{item['passed']}`, status_code=`{item['status_code']}`"
        )

    lines.extend(["", "## 命令检查", ""])

    for item in report["command_results"]:
        lines.append(
            f"- `{item['name']}`: passed=`{item['passed']}`, "
            f"returncode=`{item['returncode']}`, "
            f"duration_seconds=`{item['duration_seconds']:.2f}`"
        )

    lines.extend(["", "## 失败项", ""])

    failures = report.get("failures", [])
    if failures:
        for failure in failures:
            lines.append(f"- {failure}")
    else:
        lines.append("- 无")

    lines.append("")

    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    base_url = str(args.base_url).rstrip("/")

    print("\n===== Final Acceptance: README =====")
    readme_result = check_readme()
    print(json.dumps(readme_result, ensure_ascii=False, indent=2))

    print("\n===== Final Acceptance: HTTP =====")
    http_results: list[HttpResult] = []

    ready = check_ready(
        base_url=base_url,
        timeout=args.http_timeout,
    )
    http_results.append(ready)

    if ready.passed:
        http_results.append(
            check_search(
                base_url=base_url,
                timeout=args.http_timeout,
            )
        )
        http_results.append(
            check_answer(
                base_url=base_url,
                timeout=args.http_timeout,
            )
        )
        http_results.extend(
            check_chat(
                base_url=base_url,
                timeout=args.http_timeout,
            )
        )

    for item in http_results:
        failed_checks = [name for name, passed in item.checks.items() if passed is not True]
        print(
            f"{item.name}: passed={item.passed}, "
            f"status_code={item.status_code}, "
            f"failed_checks={failed_checks}"
        )
        if item.error:
            print("error:", item.error)

    print("\n===== Final Acceptance: Commands =====")
    command_results: list[CommandResult] = []

    if not args.skip_api_evals:
        api_eval_commands = [
            (
                "api_chat_smoke",
                [sys.executable, "scripts/39_api_chat_smoke.py"],
            ),
            (
                "api_chat_eval_suite",
                [sys.executable, "scripts/40_run_api_chat_eval_suite.py"],
            ),
            (
                "api_answer_quality_eval_suite",
                [sys.executable, "scripts/36_run_api_answer_quality_eval_suite.py"],
            ),
            (
                "api_query_routing_eval_suite",
                [sys.executable, "scripts/35_run_api_query_routing_eval_suite.py"],
            ),
            (
                "api_answer_structure_smoke",
                [sys.executable, "scripts/37_api_answer_structure_smoke.py"],
            ),
        ]

        for name, command in api_eval_commands:
            print(f"\n--- running {name} ---")
            command_results.append(
                run_command(
                    name=name,
                    command=command,
                    timeout=args.command_timeout,
                )
            )

    if not args.skip_code_quality:
        quality_commands = [
            (
                "ruff_format_check",
                ["ruff", "format", "--check", "src", "scripts", "tests"],
            ),
            (
                "ruff_check",
                ["ruff", "check", "src", "scripts", "tests"],
            ),
            (
                "mypy_src",
                ["mypy", "src"],
            ),
            (
                "pytest_all",
                ["pytest", "-q"],
            ),
        ]

        for name, command in quality_commands:
            print(f"\n--- running {name} ---")
            command_results.append(
                run_command(
                    name=name,
                    command=command,
                    timeout=args.command_timeout,
                )
            )

    http_passed = all(item.passed for item in http_results)
    commands_passed = all(item.passed for item in command_results)

    failures: list[str] = []

    if not readme_result["passed"]:
        failures.append("README 验收失败")

    for item in http_results:
        if not item.passed:
            failures.append(f"HTTP 检查失败：{item.name}")

    for item in command_results:
        if not item.passed:
            failures.append(f"命令检查失败：{item.name}")

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "base_url": base_url,
        "readme": readme_result,
        "http_passed": http_passed,
        "commands_passed": commands_passed,
        "http_results": [item.to_dict() for item in http_results],
        "command_results": [item.to_dict() for item in command_results],
        "failures": failures,
        "passed": (readme_result["passed"] is True and http_passed and commands_passed),
    }

    REPORT_JSON.parent.mkdir(parents=True, exist_ok=True)
    REPORT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    REPORT_MD.write_text(
        build_markdown_report(report),
        encoding="utf-8",
    )

    print("\n===== Final Acceptance Summary =====")
    print("readme_passed:", readme_result["passed"])
    print("http_passed:", http_passed)
    print("commands_passed:", commands_passed)
    print("failures:", failures)
    print("passed:", report["passed"])
    print("json_report:", REPORT_JSON)
    print("markdown_report:", REPORT_MD)

    if not report["passed"]:
        raise SystemExit("\nFAIL：最终项目验收未通过。")

    print("\nFINAL_ACCEPTANCE_STAGE_14B_OK")


if __name__ == "__main__":
    main()
