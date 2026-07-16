from pathlib import Path

from legal_rag.evaluation import (
    ApiRoutingHttpOutcome,
    api_routing_case_from_dict,
    contains_all_terms,
    evaluate_api_routing_case,
    load_api_routing_evaluation_cases,
)


def build_case_payload() -> dict:
    return {
        "case_id": "case-1",
        "query": "试用期最长多久",
        "expected_http_status": 200,
        "expected_answer_status": "answered",
        "expected_route_type": "current_core",
        "expected_supported": True,
        "expected_retrieval_query_terms": ["劳动合同"],
        "expected_answer_terms": ["六个月"],
        "expected_refusal_terms": [],
        "partition": "current_core",
        "statuses": ["effective"],
    }


def test_contains_all_terms() -> None:
    assert contains_all_terms(
        "劳动合同试用期最长不得超过六个月",
        ("劳动合同", "六个月"),
    )
    assert not contains_all_terms(
        "劳动合同试用期最长不得超过六个月",
        ("劳动合同", "十二个月"),
    )


def test_api_routing_case_from_dict() -> None:
    case = api_routing_case_from_dict(build_case_payload())

    assert case.case_id == "case-1"
    assert case.partition == "current_core"
    assert case.statuses == ("effective",)
    assert case.expected_retrieval_query_terms == ("劳动合同",)


def test_evaluate_api_routing_case_passed() -> None:
    case = api_routing_case_from_dict(build_case_payload())

    outcome = ApiRoutingHttpOutcome(
        status_code=200,
        body={
            "status": "answered",
            "retrieval_query": "试用期最长多久 劳动合同",
            "final_answer": "试用期最长不得超过六个月。[C1]",
            "query_route": {
                "route_type": "current_core",
                "supported": True,
            },
            "citation_validation": {
                "invalid_citations": [],
            },
        },
    )

    result = evaluate_api_routing_case(
        case=case,
        outcome=outcome,
    )

    assert result.passed is True
    assert all(result.checks.values())


def test_evaluate_api_routing_case_failed() -> None:
    case = api_routing_case_from_dict(build_case_payload())

    outcome = ApiRoutingHttpOutcome(
        status_code=200,
        body={
            "status": "answered",
            "retrieval_query": "试用期最长多久",
            "final_answer": "不知道",
            "query_route": {
                "route_type": "current_core",
                "supported": True,
            },
            "citation_validation": {
                "invalid_citations": [],
            },
        },
    )

    result = evaluate_api_routing_case(
        case=case,
        outcome=outcome,
    )

    assert result.passed is False
    assert result.checks["retrieval_query_terms_present"] is False
    assert result.checks["answer_terms_present"] is False


def test_load_api_routing_evaluation_cases(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        (
            '{"case_id":"case-1","query":"试用期最长多久",'
            '"expected_http_status":200,'
            '"expected_answer_status":"answered",'
            '"expected_route_type":"current_core",'
            '"expected_supported":true,'
            '"expected_retrieval_query_terms":["劳动合同"],'
            '"expected_answer_terms":["六个月"],'
            '"expected_refusal_terms":[],'
            '"partition":"current_core",'
            '"statuses":["effective"]}'
        ),
        encoding="utf-8",
    )

    cases = load_api_routing_evaluation_cases(path)

    assert len(cases) == 1
    assert cases[0].case_id == "case-1"
