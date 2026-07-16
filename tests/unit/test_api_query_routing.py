from legal_rag.api.pipeline import query_scope_from_route
from legal_rag.api.schemas import (
    AnswerResponse,
    CitationValidationPayload,
    QueryRoutePayload,
    SearchResponse,
)
from legal_rag.query import route_query


def build_route_payload() -> QueryRoutePayload:
    route = route_query(query="试用期最长多久")
    return QueryRoutePayload(**route.to_dict())


def test_query_scope_from_off_topic_route() -> None:
    route = route_query(query="今天北京天气怎么样")

    scope = query_scope_from_route(route)

    assert scope.in_scope is False
    assert "未命中法律领域关键词" in scope.reason


def test_search_response_accepts_query_route() -> None:
    route_payload = build_route_payload()

    response = SearchResponse(
        query="试用期最长多久",
        retrieval_query=route_payload.rewritten_query,
        partition="current_core",
        statuses=["effective"],
        query_route=route_payload,
        retrieved_document_count=8,
        reranked_document_count=5,
        context_evidence_count=5,
        evidence=[],
        passed=True,
    )

    assert response.query_route.route_type == "current_core"
    assert "劳动合同" in response.retrieval_query


def test_answer_response_accepts_query_route() -> None:
    route_payload = build_route_payload()

    response = AnswerResponse(
        query="试用期最长多久",
        retrieval_query=route_payload.rewritten_query,
        partition="current_core",
        statuses=["effective"],
        query_route=route_payload,
        status="answered",
        final_answer="答案 [C1]",
        refusal_reason=None,
        retrieved_document_count=8,
        reranked_document_count=5,
        context_evidence_count=5,
        evidence=[],
        citation_validation=CitationValidationPayload(
            available_citations=["C1"],
            used_citations=["C1"],
            invalid_citations=[],
            passed=True,
        ),
        disclaimer_present=True,
        passed=True,
    )

    assert response.status == "answered"
    assert response.query_route.supported is True
