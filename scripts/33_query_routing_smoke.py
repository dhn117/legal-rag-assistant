from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from legal_rag.core.config import PROJECT_ROOT
from legal_rag.query import QueryProcessingSettings, route_query


def main() -> None:
    settings = QueryProcessingSettings()

    samples = [
        {
            "case_id": "current_probation",
            "query": "劳动合同试用期最长多久",
            "expected_route_type": "current_core",
            "expected_supported": True,
        },
        {
            "case_id": "part_time_probation",
            "query": "非全日制用工可以约定试用期吗",
            "expected_route_type": "current_core",
            "expected_supported": True,
        },
        {
            "case_id": "off_topic_weather",
            "query": "今天北京天气怎么样",
            "expected_route_type": "off_topic",
            "expected_supported": False,
        },
        {
            "case_id": "history_old_version",
            "query": "劳动合同法修改前试用期怎么规定",
            "expected_route_type": "unsupported_history",
            "expected_supported": False,
        },
        {
            "case_id": "local_beijing",
            "query": "北京劳动合同试用期有什么地方规定",
            "expected_route_type": "unsupported_local",
            "expected_supported": False,
        },
        {
            "case_id": "supplemental_decision",
            "query": "劳动合同法修改决定有哪些内容",
            "expected_route_type": "current_supplemental",
            "expected_supported": True,
        },
    ]

    results: list[dict[str, Any]] = []

    for sample in samples:
        route = route_query(
            query=str(sample["query"]),
            settings=settings,
        )

        checks = {
            "route_type_matches": (route.route_type == sample["expected_route_type"]),
            "supported_matches": (route.supported is sample["expected_supported"]),
            "normalized_query_non_empty": bool(route.normalized_query),
            "rewritten_query_non_empty": bool(route.rewritten_query),
        }

        passed = all(checks.values())

        results.append(
            {
                "case_id": sample["case_id"],
                "query": sample["query"],
                "expected_route_type": sample["expected_route_type"],
                "expected_supported": sample["expected_supported"],
                "route": route.to_dict(),
                "checks": checks,
                "passed": passed,
            }
        )

        print("\n---", sample["case_id"], "---")
        print("query:", sample["query"])
        print("route_type:", route.route_type)
        print("supported:", route.supported)
        print("rewritten_query:", route.rewritten_query)
        print("passed:", passed)

    passed_count = sum(1 for item in results if item["passed"])

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "case_count": len(results),
        "passed_case_count": passed_count,
        "failed_case_count": len(results) - passed_count,
        "results": results,
        "passed": passed_count == len(results),
    }

    output = PROJECT_ROOT / "data" / "reports" / "query_routing_smoke_report.json"

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== Query Routing Smoke =====")
    print("case_count:", report["case_count"])
    print("passed_case_count:", report["passed_case_count"])
    print("failed_case_count:", report["failed_case_count"])
    print("passed:", report["passed"])
    print("\n报告文件：", output.resolve(), sep="")

    if not report["passed"]:
        raise SystemExit("\nFAIL：查询改写与法律意图路由 smoke 未通过。")

    print("\nPASS：查询改写与法律意图路由 smoke 通过。")


if __name__ == "__main__":
    main()
