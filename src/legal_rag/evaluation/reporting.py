from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class EvaluationReportSummary:
    case_count: int
    passed_case_count: int
    failed_case_count: int
    pass_rate: float
    failed_cases: tuple[str, ...]
    suite_passed: bool
    min_pass_rate: float
    allow_failed_cases: bool
    threshold_passed: bool
    failed_cases_allowed_passed: bool
    regression_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_count": self.case_count,
            "passed_case_count": self.passed_case_count,
            "failed_case_count": self.failed_case_count,
            "pass_rate": self.pass_rate,
            "failed_cases": list(self.failed_cases),
            "suite_passed": self.suite_passed,
            "min_pass_rate": self.min_pass_rate,
            "allow_failed_cases": self.allow_failed_cases,
            "threshold_passed": self.threshold_passed,
            "failed_cases_allowed_passed": self.failed_cases_allowed_passed,
            "regression_passed": self.regression_passed,
        }


def load_eval_report(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"评测 JSON 报告不存在：{path}")

    payload = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(payload, dict):
        raise ValueError("评测 JSON 报告必须是 object")

    if "results" not in payload:
        raise ValueError("评测 JSON 报告缺少 results 字段")

    if not isinstance(payload["results"], list):
        raise ValueError("评测 JSON 报告 results 字段必须是 list")

    return payload


def summarize_eval_report(
    *,
    report: dict[str, Any],
    min_pass_rate: float,
    allow_failed_cases: bool,
) -> EvaluationReportSummary:
    case_count = int(report.get("case_count", 0))
    passed_case_count = int(report.get("passed_case_count", 0))
    failed_case_count = int(report.get("failed_case_count", 0))
    pass_rate = float(report.get("pass_rate", 0.0))

    failed_cases_raw = report.get("failed_cases", [])
    if not isinstance(failed_cases_raw, list):
        raise ValueError("failed_cases 必须是 list")

    failed_cases = tuple(str(item) for item in failed_cases_raw)
    suite_passed = bool(report.get("passed", False))

    threshold_passed = pass_rate >= min_pass_rate
    failed_cases_allowed_passed = True if allow_failed_cases else failed_case_count == 0
    regression_passed = threshold_passed and failed_cases_allowed_passed

    return EvaluationReportSummary(
        case_count=case_count,
        passed_case_count=passed_case_count,
        failed_case_count=failed_case_count,
        pass_rate=pass_rate,
        failed_cases=failed_cases,
        suite_passed=suite_passed,
        min_pass_rate=min_pass_rate,
        allow_failed_cases=allow_failed_cases,
        threshold_passed=threshold_passed,
        failed_cases_allowed_passed=failed_cases_allowed_passed,
        regression_passed=regression_passed,
    )


def truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def failed_results(report: dict[str, Any]) -> list[dict[str, Any]]:
    results = report.get("results", [])
    if not isinstance(results, list):
        raise ValueError("results 必须是 list")

    return [item for item in results if isinstance(item, dict) and item.get("passed") is not True]


def write_failed_cases_jsonl(*, report: dict[str, Any], path: Path) -> int:
    failed = failed_results(report)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [json.dumps(item, ensure_ascii=False) for item in failed]
    content = "\n".join(lines)
    if content:
        content += "\n"

    path.write_text(content, encoding="utf-8")
    return len(failed)


def _bool_mark(value: bool) -> str:
    return "✅" if value else "❌"


def _safe_cell(value: object) -> str:
    return str(value).replace("\n", "<br>")


def render_markdown_report(
    *,
    report: dict[str, Any],
    summary: EvaluationReportSummary,
    max_answer_chars: int,
) -> str:
    results = report.get("results", [])
    if not isinstance(results, list):
        raise ValueError("results 必须是 list")

    lines: list[str] = []

    lines.append("# Legal RAG Evaluation Report")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Case count: `{summary.case_count}`")
    lines.append(f"- Passed cases: `{summary.passed_case_count}`")
    lines.append(f"- Failed cases: `{summary.failed_case_count}`")
    lines.append(f"- Pass rate: `{summary.pass_rate:.4f}`")
    lines.append(f"- Required minimum pass rate: `{summary.min_pass_rate:.4f}`")
    lines.append(f"- Allow failed cases: `{summary.allow_failed_cases}`")
    lines.append(f"- Regression passed: {_bool_mark(summary.regression_passed)}")
    lines.append("")

    lines.append("## Case Overview")
    lines.append("")
    lines.append("| Case ID | Status | Passed | Retrieved | Reranked | Evidence | Failed Checks |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")

    for item in results:
        if not isinstance(item, dict):
            continue

        outcome = item.get("outcome", {})
        checks = item.get("checks", {})

        if not isinstance(outcome, dict):
            outcome = {}
        if not isinstance(checks, dict):
            checks = {}

        failed_checks = [name for name, passed in checks.items() if passed is not True]

        lines.append(
            "| "
            f"{_safe_cell(item.get('case_id', ''))} | "
            f"{_safe_cell(outcome.get('status', ''))} | "
            f"{_bool_mark(item.get('passed') is True)} | "
            f"{_safe_cell(outcome.get('retrieved_document_count', ''))} | "
            f"{_safe_cell(outcome.get('reranked_document_count', ''))} | "
            f"{_safe_cell(outcome.get('context_evidence_count', ''))} | "
            f"{_safe_cell(', '.join(failed_checks) or '-')}"
            " |"
        )

    lines.append("")
    lines.append("## Case Details")
    lines.append("")

    for item in results:
        if not isinstance(item, dict):
            continue

        outcome = item.get("outcome", {})
        checks = item.get("checks", {})

        if not isinstance(outcome, dict):
            outcome = {}
        if not isinstance(checks, dict):
            checks = {}

        case_id = str(item.get("case_id", ""))
        query = str(item.get("query", ""))
        final_answer = str(outcome.get("final_answer", ""))

        failed_checks = [name for name, passed in checks.items() if passed is not True]

        lines.append(f"### {case_id}")
        lines.append("")
        lines.append(f"- Query: `{query}`")
        lines.append(f"- Status: `{outcome.get('status', '')}`")
        lines.append(f"- Passed: {_bool_mark(item.get('passed') is True)}")
        lines.append(f"- Used citations: `{outcome.get('used_citations', [])}`")
        lines.append(f"- Invalid citations: `{outcome.get('invalid_citations', [])}`")
        lines.append(f"- Failed checks: `{failed_checks or []}`")
        lines.append("")
        lines.append("Answer excerpt:")
        lines.append("")
        lines.append("```text")
        lines.append(truncate_text(final_answer, max_answer_chars))
        lines.append("```")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_markdown_report(*, markdown: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
