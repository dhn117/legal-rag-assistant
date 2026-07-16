import json
from pathlib import Path

from legal_rag.evaluation import (
    EvaluationEvidence,
    EvaluationOutcome,
    evaluate_case_result,
    load_evaluation_cases,
    text_contains_any,
)


def test_load_evaluation_cases(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cases.jsonl"

    path.write_text(
        json.dumps(
            {
                "case_id": "case-1",
                "query": "劳动合同试用期最长多久",
                "partition": "current_core",
                "statuses": ["effective"],
                "expected_status": "answered",
                "expected_refusal": False,
                "expected_evidence_titles_any": ["中华人民共和国劳动合同法"],
                "expected_evidence_articles_any": ["第十九条"],
                "expected_answer_terms_any": ["六个月"],
                "citation_required": True,
                "min_retrieved_count": 8,
                "min_reranked_count": 5,
                "min_context_evidence_count": 5,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    cases = load_evaluation_cases(path)

    assert len(cases) == 1
    assert cases[0].case_id == "case-1"
    assert cases[0].statuses == ("effective",)


def test_text_contains_any() -> None:
    assert text_contains_any(
        text="试用期最长不得超过六个月",
        candidates=("六个月",),
    )

    assert not text_contains_any(
        text="试用期不得超过一个月",
        candidates=("六个月",),
    )

    assert text_contains_any(
        text="任意内容",
        candidates=(),
    )


def test_evaluate_case_result_passes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cases.jsonl"

    path.write_text(
        json.dumps(
            {
                "case_id": "case-1",
                "query": "劳动合同试用期最长多久",
                "partition": "current_core",
                "statuses": ["effective"],
                "expected_status": "answered",
                "expected_refusal": False,
                "expected_evidence_titles_any": ["中华人民共和国劳动合同法"],
                "expected_evidence_articles_any": ["第十九条"],
                "expected_answer_terms_any": ["六个月"],
                "citation_required": True,
                "min_retrieved_count": 8,
                "min_reranked_count": 5,
                "min_context_evidence_count": 5,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    case = load_evaluation_cases(path)[0]

    outcome = EvaluationOutcome(
        case_id="case-1",
        query="劳动合同试用期最长多久",
        status="answered",
        final_answer=(
            "试用期最长不得超过六个月 [C1]。\n\n提示：以上仅为法律信息参考，不构成正式法律意见。"
        ),
        pipeline_passed=True,
        disclaimer_present=True,
        retrieved_document_count=8,
        reranked_document_count=5,
        context_evidence_count=5,
        evidence=(
            EvaluationEvidence(
                citation_id="C1",
                title="中华人民共和国劳动合同法",
                article_number="第十九条",
                content="第十九条 试用期不得超过六个月。",
            ),
        ),
        used_citations=("C1",),
        invalid_citations=(),
    )

    result = evaluate_case_result(
        case=case,
        outcome=outcome,
    )

    assert result.passed is True
    assert all(result.checks.values())
