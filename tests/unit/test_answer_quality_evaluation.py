from pathlib import Path

from legal_rag.evaluation import (
    ApiAnswerQualityOutcome,
    api_answer_quality_case_from_dict,
    evaluate_api_answer_quality_case,
    has_citation_marker,
    has_direct_answer,
    load_api_answer_quality_cases,
)


def build_case_payload() -> dict:
    return {
        "case_id": "quality-1",
        "query": "试用期最长多久",
        "expected_status": "answered",
        "expected_route_type": "current_core",
        "expected_terms": ["六个月"],
        "forbidden_terms": [],
        "min_used_citations": 1,
        "require_disclaimer": True,
        "require_direct_answer": True,
        "partition": "current_core",
        "statuses": ["effective"],
    }


def test_has_citation_marker() -> None:
    assert has_citation_marker("答案 [C1]")
    assert not has_citation_marker("答案")


def test_has_direct_answer() -> None:
    assert has_direct_answer(
        text="试用期最长不得超过六个月。[C1]",
        query="试用期最长多久",
    )

    assert not has_direct_answer(
        text="根据《劳动合同法》的规定，试用期最长不得超过六个月。[C1]",
        query="试用期最长多久",
    )


def test_api_answer_quality_case_from_dict() -> None:
    case = api_answer_quality_case_from_dict(build_case_payload())

    assert case.case_id == "quality-1"
    assert case.expected_terms == ("六个月",)
    assert case.min_used_citations == 1


def test_evaluate_api_answer_quality_case_passed() -> None:
    case = api_answer_quality_case_from_dict(build_case_payload())

    outcome = ApiAnswerQualityOutcome(
        status_code=200,
        body={
            "status": "answered",
            "final_answer": (
                "试用期最长不得超过六个月。[C1]\n\n提示：以上仅为法律信息参考，不构成正式法律意见。"
            ),
            "query_route": {
                "route_type": "current_core",
            },
            "citation_validation": {
                "used_citations": ["C1"],
                "invalid_citations": [],
            },
            "disclaimer_present": True,
        },
    )

    result = evaluate_api_answer_quality_case(
        case=case,
        outcome=outcome,
    )

    assert result.passed is True
    assert result.score == 1.0


def test_evaluate_api_answer_quality_case_failed_direct_answer() -> None:
    case = api_answer_quality_case_from_dict(build_case_payload())

    outcome = ApiAnswerQualityOutcome(
        status_code=200,
        body={
            "status": "answered",
            "final_answer": (
                "根据《劳动合同法》的规定，试用期最长不得超过六个月。[C1]\n\n"
                "提示：以上仅为法律信息参考，不构成正式法律意见。"
            ),
            "query_route": {
                "route_type": "current_core",
            },
            "citation_validation": {
                "used_citations": ["C1"],
                "invalid_citations": [],
            },
            "disclaimer_present": True,
        },
    )

    result = evaluate_api_answer_quality_case(
        case=case,
        outcome=outcome,
    )

    assert result.passed is False
    assert result.checks["direct_answer_ok"] is False


def test_load_api_answer_quality_cases(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        (
            '{"case_id":"quality-1","query":"试用期最长多久",'
            '"expected_status":"answered",'
            '"expected_route_type":"current_core",'
            '"expected_terms":["六个月"],'
            '"forbidden_terms":[],'
            '"min_used_citations":1,'
            '"require_disclaimer":true,'
            '"require_direct_answer":true,'
            '"partition":"current_core",'
            '"statuses":["effective"]}'
        ),
        encoding="utf-8",
    )

    cases = load_api_answer_quality_cases(path)

    assert len(cases) == 1
    assert cases[0].case_id == "quality-1"
