from langchain_core.documents import Document

from legal_rag.answering import (
    AnswerSafetySettings,
    assess_context_evidence,
    assess_query_scope,
    build_query_refusal_result,
    normalize_answer_for_safety,
    remove_invalid_citations,
    validate_answer_citations,
)
from legal_rag.context import (
    ContextPackSettings,
    build_context_pack,
)


def build_pack():
    document = Document(
        page_content=("第十九条 劳动合同期限三个月以上不满一年的，试用期不得超过一个月。"),
        metadata={
            "chunk_id": "chunk-001",
            "document_id": "doc-001",
            "title": "中华人民共和国劳动合同法",
            "article_number": "第十九条",
            "status": "effective",
            "dataset_partition": "current_core",
            "rerank_score": 1.2,
        },
    )

    return build_context_pack(
        query="试用期最长多久",
        documents=[
            document,
        ],
        settings=ContextPackSettings(
            max_items=5,
            max_chars_per_item=1000,
        ),
    )


def test_assess_query_scope_accepts_legal_query() -> None:
    settings = AnswerSafetySettings()

    result = assess_query_scope(
        query="劳动合同试用期最长多久",
        settings=settings,
    )

    assert result.in_scope is True
    assert result.matched_keywords


def test_assess_query_scope_rejects_off_topic_query() -> None:
    settings = AnswerSafetySettings()

    result = assess_query_scope(
        query="今天北京天气怎么样",
        settings=settings,
    )

    assert result.in_scope is False
    assert "拒绝进入法律 RAG" in result.reason


def test_assess_context_evidence_passes() -> None:
    pack = build_pack()

    result = assess_context_evidence(
        context_pack=pack,
        settings=AnswerSafetySettings(
            min_evidence_count=1,
            min_top_rerank_score=0.1,
        ),
    )

    assert result.passed is True
    assert result.top_rerank_score == 1.2


def test_remove_invalid_citations() -> None:
    pack = build_pack()

    cleaned = remove_invalid_citations(
        answer="结论 [C1]，错误引用 [C9]。",
        context_pack=pack,
    )

    assert "[C1]" in cleaned
    assert "[C9]" not in cleaned


def test_normalize_answer_for_safety() -> None:
    pack = build_pack()

    settings = AnswerSafetySettings()

    normalized = normalize_answer_for_safety(
        answer="试用期限制应依据劳动合同法判断 [C9]。",
        context_pack=pack,
        settings=settings,
    )

    assert "[C9]" not in normalized
    assert "[C1]" in normalized
    assert "不构成正式法律意见" in normalized

    validation = validate_answer_citations(
        answer=normalized,
        context_pack=pack,
        require_citation=True,
    )

    assert validation.passed is True


def test_build_query_refusal_result() -> None:
    settings = AnswerSafetySettings()

    query_scope = assess_query_scope(
        query="今天北京天气怎么样",
        settings=settings,
    )

    result = build_query_refusal_result(
        query="今天北京天气怎么样",
        query_scope=query_scope,
        settings=settings,
    )

    assert result.status == "refused"
    assert result.passed is True
    assert "现有证据不足" in result.final_answer
    assert "不构成正式法律意见" in result.final_answer
