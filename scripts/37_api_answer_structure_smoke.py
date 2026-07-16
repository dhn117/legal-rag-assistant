from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from urllib import error, request

from legal_rag.core.config import PROJECT_ROOT


def post_answer(
    query: str,
) -> dict[str, Any]:
    payload = {
        "query": query,
        "partition": "current_core",
        "statuses": ["effective"],
    }

    data = json.dumps(
        payload,
        ensure_ascii=False,
    ).encode("utf-8")

    req = request.Request(
        "http://127.0.0.1:8000/answer",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=900) as response:
            body = json.loads(response.read().decode("utf-8"))
            body["http_status"] = response.status
            return body

    except error.HTTPError as exc:
        body = json.loads(exc.read().decode("utf-8"))
        body["http_status"] = exc.code
        return body


def main() -> None:
    result = post_answer("试用期最长多久")
    final_answer = str(result.get("final_answer", ""))

    checks = {
        "http_status_200": result.get("http_status") == 200,
        "status_answered": result.get("status") == "answered",
        "has_conclusion_section": "结论：" in final_answer,
        "has_legal_basis_section": "法律依据：" in final_answer,
        "has_application_notes_section": "适用说明：" in final_answer,
        "has_disclaimer": "不构成正式法律意见" in final_answer,
        "has_citation": "[C" in final_answer,
        "route_current_core": (result.get("query_route", {}).get("route_type") == "current_core"),
    }

    passed = all(checks.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "query": "试用期最长多久",
        "response": result,
        "checks": checks,
        "passed": passed,
    }

    output = PROJECT_ROOT / "data/reports/api_answer_structure_smoke_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== API Answer Structure Smoke =====")
    for name, value in checks.items():
        print(f"{name}: {value}")
    print("passed:", passed)
    print("\n报告文件：", output.resolve(), sep="")

    if not passed:
        raise SystemExit("\nFAIL：API 结构化答案 smoke 未通过。")

    print("\nPASS：API 结构化答案 smoke 通过。")


if __name__ == "__main__":
    main()
