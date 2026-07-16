from legal_rag.api.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationRewritePayload,
    QueryRoutePayload,
)


def build_route_payload() -> QueryRoutePayload:
    return QueryRoutePayload(
        original_query="劳动合同试用期最长多久",
        normalized_query="劳动合同试用期最长多久",
        rewritten_query="劳动合同试用期最长多久 试用期最长 不得超过",
        route_type="current_core",
        in_scope=True,
        supported=True,
        dataset_partitions=["current_core"],
        statuses=["effective"],
        matched_legal_keywords=["劳动", "合同", "试用期"],
        matched_history_keywords=[],
        matched_supplemental_keywords=[],
        matched_regions=[],
        reasons=["识别为现行中央核心法律法规查询"],
        warnings=[],
    )


def test_chat_request() -> None:
    request = ChatRequest(
        conversation_id="conv_test",
        query="那不满三个月呢？",
        partition="current_core",
        statuses=["effective"],
    )

    assert request.conversation_id == "conv_test"
    assert request.query == "那不满三个月呢？"


def test_chat_response() -> None:
    response = ChatResponse(
        conversation_id="conv_test",
        turn_id="turn_test",
        user_query="那不满三个月呢？",
        standalone_query="劳动合同期限不满三个月可以约定试用期吗",
        conversation_rewrite=ConversationRewritePayload(
            original_query="那不满三个月呢？",
            standalone_query="劳动合同期限不满三个月可以约定试用期吗",
            used_history=True,
            reason="根据最近会话历史改写追问",
            source_turn_ids=["turn_previous"],
        ),
        recent_turn_count=1,
        query="劳动合同期限不满三个月可以约定试用期吗",
        retrieval_query="劳动合同期限不满三个月可以约定试用期吗",
        partition="current_core",
        statuses=["effective"],
        query_route=build_route_payload(),
        status="answered",
        final_answer="结论：不得约定试用期。[C1]",
        refusal_reason=None,
        retrieved_document_count=8,
        reranked_document_count=5,
        context_evidence_count=5,
        evidence=[],
        citation_validation=None,
        disclaimer_present=True,
        passed=True,
    )

    assert response.conversation_id == "conv_test"
    assert response.conversation_rewrite.used_history is True
    assert response.standalone_query == "劳动合同期限不满三个月可以约定试用期吗"
