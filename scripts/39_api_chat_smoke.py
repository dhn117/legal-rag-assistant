from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from urllib import error, request

from legal_rag.core.config import PROJECT_ROOT


def post_chat(
    payload: dict[str, Any],
) -> dict[str, Any]:
    data = json.dumps(
        payload,
        ensure_ascii=False,
    ).encode("utf-8")

    req = request.Request(
        "http://127.0.0.1:8000/chat",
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
        raw = exc.read().decode("utf-8")
        body = json.loads(raw) if raw.strip() else {}
        body["http_status"] = exc.code
        return body


def main() -> None:
    turn1 = post_chat(
        {
            "query": "劳动合同试用期最长多久",
            "partition": "current_core",
            "statuses": ["effective"],
        }
    )

    conversation_id = str(turn1.get("conversation_id", ""))

    turn2 = post_chat(
        {
            "conversation_id": conversation_id,
            "query": "那不满三个月呢？",
            "partition": "current_core",
            "statuses": ["effective"],
        }
    )

    turn3 = post_chat(
        {
            "conversation_id": conversation_id,
            "query": "那非全日制呢？",
            "partition": "current_core",
            "statuses": ["effective"],
        }
    )

    turn2_answer = str(turn2.get("final_answer", ""))
    turn3_answer = str(turn3.get("final_answer", ""))

    checks = {
        "turn1_http_200": turn1.get("http_status") == 200,
        "turn1_answered": turn1.get("status") == "answered",
        "conversation_id_created": conversation_id.startswith("conv_"),
        "turn2_http_200": turn2.get("http_status") == 200,
        "turn2_uses_history": (turn2.get("conversation_rewrite", {}).get("used_history") is True),
        "turn2_rewritten": (
            turn2.get("standalone_query") == "劳动合同期限不满三个月可以约定试用期吗"
        ),
        "turn2_answered": turn2.get("status") == "answered",
        "turn2_expected_answer": "不得约定试用期" in turn2_answer,
        "turn3_http_200": turn3.get("http_status") == 200,
        "turn3_uses_history": (turn3.get("conversation_rewrite", {}).get("used_history") is True),
        "turn3_rewritten": (turn3.get("standalone_query") == "非全日制用工可以约定试用期吗"),
        "turn3_answered": turn3.get("status") == "answered",
        "turn3_expected_answer": "不得约定试用期" in turn3_answer,
    }

    passed = all(checks.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "conversation_id": conversation_id,
        "turn1": turn1,
        "turn2": turn2,
        "turn3": turn3,
        "checks": checks,
        "passed": passed,
    }

    output = PROJECT_ROOT / "data/reports/api_chat_smoke_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== API Chat Smoke =====")
    for name, value in checks.items():
        print(f"{name}: {value}")
    print("conversation_id:", conversation_id)
    print("passed:", passed)
    print("\n报告文件：", output.resolve(), sep="")

    if not passed:
        raise SystemExit("\nFAIL：API /chat 多轮问答 smoke 未通过。")

    print("\nPASS：API /chat 多轮问答 smoke 通过。")


if __name__ == "__main__":
    main()
