from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from legal_rag.evaluation import (
    EvaluationSettings,
    load_eval_report,
    render_markdown_report,
    summarize_eval_report,
    write_failed_cases_jsonl,
    write_markdown_report,
)


def main() -> None:
    settings = EvaluationSettings()

    report = load_eval_report(settings.report_json)

    summary = summarize_eval_report(
        report=report,
        min_pass_rate=settings.min_pass_rate,
        allow_failed_cases=settings.allow_failed_cases,
    )

    markdown = render_markdown_report(
        report=report,
        summary=summary,
        max_answer_chars=settings.max_answer_chars,
    )

    write_markdown_report(
        markdown=markdown,
        path=settings.report_markdown,
    )

    failed_case_count = write_failed_cases_jsonl(
        report=report,
        path=settings.failed_cases_jsonl,
    )

    regression_payload: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "source_report_json": str(settings.report_json),
        "markdown_report": str(settings.report_markdown),
        "failed_cases_jsonl": str(settings.failed_cases_jsonl),
        "failed_case_count_written": failed_case_count,
        "summary": summary.to_dict(),
        "passed": summary.regression_passed,
    }

    settings.regression_report_json.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    settings.regression_report_json.write_text(
        json.dumps(
            regression_payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== RAG Evaluation Regression Report =====")
    print("source_report_json:", settings.report_json)
    print("markdown_report:", settings.report_markdown)
    print("failed_cases_jsonl:", settings.failed_cases_jsonl)
    print("regression_report_json:", settings.regression_report_json)
    print("case_count:", summary.case_count)
    print("passed_case_count:", summary.passed_case_count)
    print("failed_case_count:", summary.failed_case_count)
    print("pass_rate:", summary.pass_rate)
    print("min_pass_rate:", summary.min_pass_rate)
    print("allow_failed_cases:", summary.allow_failed_cases)
    print("threshold_passed:", summary.threshold_passed)
    print("failed_cases_allowed_passed:", summary.failed_cases_allowed_passed)
    print("regression_passed:", summary.regression_passed)

    if not summary.regression_passed:
        raise SystemExit("\nFAIL：RAG 评测回归阈值未通过。")

    print("\nPASS：RAG 评测回归阈值通过。")


if __name__ == "__main__":
    main()
