from pathlib import Path

from legal_rag.conversation import (
    ConversationSettings,
    SQLiteConversationStore,
    is_followup_query,
    rewrite_followup_query,
)


def test_conversation_settings_path() -> None:
    settings = ConversationSettings()

    assert settings.store_path.is_absolute()
    assert settings.max_history_turns > 0


def test_is_followup_query() -> None:
    assert is_followup_query("那不满三个月呢？")
    assert is_followup_query("非全日制呢")
    assert not is_followup_query("劳动合同试用期最长多久")


def test_sqlite_conversation_store_add_and_read(
    tmp_path: Path,
) -> None:
    store = SQLiteConversationStore(tmp_path / "conversation.sqlite3")
    conversation_id = store.create_conversation("conv_test")

    turn = store.add_turn(
        conversation_id=conversation_id,
        user_query="劳动合同试用期最长多久",
        standalone_query="劳动合同试用期最长多久",
        retrieval_query="劳动合同试用期最长多久 试用期最长 不得超过",
        route_type="current_core",
        status="answered",
        final_answer="试用期最长不得超过六个月。[C1]",
        used_citations=("[C1]",),
    )

    assert turn.conversation_id == "conv_test"
    assert store.count_turns(conversation_id="conv_test") == 1

    context = store.get_context(
        conversation_id="conv_test",
        max_turns=6,
    )

    assert context.has_history is True
    assert context.latest_turn is not None
    assert context.latest_turn.final_answer == "试用期最长不得超过六个月。[C1]"


def test_rewrite_followup_probation_short_contract(
    tmp_path: Path,
) -> None:
    store = SQLiteConversationStore(tmp_path / "conversation.sqlite3")
    conversation_id = store.create_conversation("conv_test")

    store.add_turn(
        conversation_id=conversation_id,
        user_query="劳动合同试用期最长多久",
        standalone_query="劳动合同试用期最长多久",
        retrieval_query="劳动合同试用期最长多久 试用期最长 不得超过",
        route_type="current_core",
        status="answered",
        final_answer="试用期最长不得超过六个月。[C1]",
        used_citations=("[C1]",),
    )

    context = store.get_context(
        conversation_id=conversation_id,
        max_turns=6,
    )

    result = rewrite_followup_query(
        query="那不满三个月呢？",
        context=context,
        settings=ConversationSettings(store_path=tmp_path / "conversation.sqlite3"),
    )

    assert result.used_history is True
    assert result.standalone_query == "劳动合同期限不满三个月可以约定试用期吗"


def test_rewrite_followup_part_time(
    tmp_path: Path,
) -> None:
    store = SQLiteConversationStore(tmp_path / "conversation.sqlite3")
    conversation_id = store.create_conversation("conv_test")

    store.add_turn(
        conversation_id=conversation_id,
        user_query="劳动合同试用期最长多久",
        standalone_query="劳动合同试用期最长多久",
        route_type="current_core",
        status="answered",
        final_answer="试用期最长不得超过六个月。[C1]",
    )

    context = store.get_context(
        conversation_id=conversation_id,
        max_turns=6,
    )

    result = rewrite_followup_query(
        query="那非全日制呢？",
        context=context,
        settings=ConversationSettings(store_path=tmp_path / "conversation.sqlite3"),
    )

    assert result.used_history is True
    assert result.standalone_query == "非全日制用工可以约定试用期吗"
