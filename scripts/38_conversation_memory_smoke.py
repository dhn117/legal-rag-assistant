from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from legal_rag.conversation import (
    ConversationSettings,
    SQLiteConversationStore,
    rewrite_followup_query,
)
from legal_rag.core.config import PROJECT_ROOT


def main() -> None:
    settings = ConversationSettings()
    store = SQLiteConversationStore.from_settings(settings)

    conversation_id = store.create_conversation()

    first_turn = store.add_turn(
        conversation_id=conversation_id,
        user_query="劳动合同试用期最长多久",
        standalone_query="劳动合同试用期最长多久",
        retrieval_query="劳动合同试用期最长多久 试用期最长 不得超过",
        route_type="current_core",
        status="answered",
        final_answer="结论：试用期最长不得超过六个月。[C1]",
        used_citations=("[C1]",),
    )

    context = store.get_context(
        conversation_id=conversation_id,
        max_turns=settings.max_history_turns,
    )

    rewrite_short_contract = rewrite_followup_query(
        query="那不满三个月呢？",
        context=context,
        settings=settings,
    )

    second_turn = store.add_turn(
        conversation_id=conversation_id,
        user_query="那不满三个月呢？",
        standalone_query=rewrite_short_contract.standalone_query,
        retrieval_query=rewrite_short_contract.standalone_query,
        route_type="current_core",
        status="answered",
        final_answer="结论：劳动合同期限不满三个月的，不得约定试用期。[C2]",
        used_citations=("[C2]",),
        metadata={
            "conversation_rewrite": rewrite_short_contract.to_dict(),
        },
    )

    context_after_second = store.get_context(
        conversation_id=conversation_id,
        max_turns=settings.max_history_turns,
    )

    rewrite_part_time = rewrite_followup_query(
        query="那非全日制呢？",
        context=context_after_second,
        settings=settings,
    )

    checks = {
        "conversation_created": conversation_id.startswith("conv_"),
        "first_turn_saved": first_turn.turn_id.startswith("turn_"),
        "second_turn_saved": second_turn.turn_id.startswith("turn_"),
        "turn_count_is_2": store.count_turns(conversation_id=conversation_id) == 2,
        "short_contract_rewritten": (
            rewrite_short_contract.standalone_query == "劳动合同期限不满三个月可以约定试用期吗"
        ),
        "part_time_rewritten": (
            rewrite_part_time.standalone_query == "非全日制用工可以约定试用期吗"
        ),
        "rewrite_uses_history": (
            rewrite_short_contract.used_history and rewrite_part_time.used_history
        ),
    }

    passed = all(checks.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "conversation_id": conversation_id,
        "first_turn": first_turn.to_dict(),
        "second_turn": second_turn.to_dict(),
        "rewrite_short_contract": rewrite_short_contract.to_dict(),
        "rewrite_part_time": rewrite_part_time.to_dict(),
        "checks": checks,
        "passed": passed,
    }

    output = PROJECT_ROOT / "data/reports/conversation_memory_smoke_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n===== Conversation Memory Smoke =====")
    for name, value in checks.items():
        print(f"{name}: {value}")
    print("conversation_id:", conversation_id)
    print("passed:", passed)
    print("\n报告文件：", output.resolve(), sep="")

    if not passed:
        raise SystemExit("\nFAIL：多轮对话会话记忆 smoke 未通过。")

    print("\nPASS：多轮对话会话记忆 smoke 通过。")


if __name__ == "__main__":
    main()
