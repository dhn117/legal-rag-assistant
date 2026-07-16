from __future__ import annotations

import re
import unicodedata

from legal_rag.conversation.config import ConversationSettings
from legal_rag.conversation.models import (
    ConversationContext,
    ConversationRewriteResult,
)

FOLLOWUP_MARKERS = (
    "那",
    "那么",
    "这个",
    "这种",
    "上述",
    "前面",
    "刚才",
    "继续",
    "呢",
)


def normalize_user_query(
    query: str,
    *,
    max_chars: int,
) -> str:
    normalized = unicodedata.normalize("NFKC", query)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    if len(normalized) > max_chars:
        normalized = normalized[:max_chars].strip()

    return normalized


def joined_history_text(
    context: ConversationContext,
) -> str:
    pieces: list[str] = []

    for turn in context.recent_turns:
        pieces.append(turn.user_query)
        pieces.append(turn.standalone_query)

        if turn.retrieval_query:
            pieces.append(turn.retrieval_query)

        if turn.final_answer:
            pieces.append(turn.final_answer[:300])

    return "\n".join(pieces)


def is_followup_query(
    query: str,
) -> bool:
    stripped = query.strip()

    if not stripped:
        return False

    if stripped.startswith(FOLLOWUP_MARKERS):
        return True

    if stripped.endswith("呢？") or stripped.endswith("呢"):
        return True

    return len(stripped) <= 14 and any(
        marker in stripped
        for marker in (
            "怎么办",
            "可以吗",
            "合法吗",
            "赔偿",
            "一年",
            "三个月",
            "非全日制",
        )
    )


def infer_history_topic(
    context: ConversationContext,
) -> str:
    text = joined_history_text(context)

    if "非全日制" in text:
        return "非全日制用工"

    if "试用期" in text:
        return "劳动合同试用期"

    if "辞退" in text or "解除劳动合同" in text:
        return "劳动合同解除"

    if "工资" in text:
        return "劳动报酬"

    if "劳动合同" in text:
        return "劳动合同"

    return ""


def rewrite_by_rules(
    *,
    query: str,
    topic: str,
    history_text: str,
) -> str:
    if "试用期" in topic or "试用期" in history_text:
        if "不满三个月" in query or "三个月" in query:
            return "劳动合同期限不满三个月可以约定试用期吗"

        if "非全日制" in query:
            return "非全日制用工可以约定试用期吗"

        if "违法" in query or "怎么办" in query or "责任" in query:
            return "违法约定试用期有什么法律责任"

        if "赔偿" in query:
            return "违法约定试用期如何赔偿"

        if "一年" in query:
            return "劳动合同期限一年以上不满三年的试用期最长多久"

    if topic:
        return f"{topic} {query}"

    return query


def rewrite_followup_query(
    *,
    query: str,
    context: ConversationContext,
    settings: ConversationSettings | None = None,
) -> ConversationRewriteResult:
    if settings is None:
        settings = ConversationSettings()

    normalized_query = normalize_user_query(
        query,
        max_chars=settings.max_query_chars,
    )

    if not settings.enable or not settings.enable_followup_rewrite:
        return ConversationRewriteResult(
            original_query=query,
            standalone_query=normalized_query,
            used_history=False,
            reason="多轮改写未启用",
            source_turn_ids=(),
        )

    if not context.has_history:
        return ConversationRewriteResult(
            original_query=query,
            standalone_query=normalized_query,
            used_history=False,
            reason="无历史对话",
            source_turn_ids=(),
        )

    if not is_followup_query(normalized_query):
        return ConversationRewriteResult(
            original_query=query,
            standalone_query=normalized_query,
            used_history=False,
            reason="识别为完整问题",
            source_turn_ids=(),
        )

    history_text = joined_history_text(context)
    topic = infer_history_topic(context)

    standalone_query = rewrite_by_rules(
        query=normalized_query,
        topic=topic,
        history_text=history_text,
    )

    source_turn_ids = tuple(turn.turn_id for turn in context.recent_turns)

    return ConversationRewriteResult(
        original_query=query,
        standalone_query=standalone_query,
        used_history=standalone_query != normalized_query,
        reason="根据最近会话历史改写追问",
        source_turn_ids=source_turn_ids,
    )
