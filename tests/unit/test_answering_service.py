from langchain_core.documents import Document

from legal_rag.answering import (
    AnswerSettings,
    ensure_citation_policy,
    extract_citation_ids,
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
            "rerank_score": 0.91,
        },
    )

    return build_context_pack(
        query="劳动合同试用期最长多久",
        documents=[
            document,
        ],
        settings=ContextPackSettings(
            max_items=5,
            max_chars_per_item=1000,
        ),
    )


def test_extract_citation_ids() -> None:
    assert extract_citation_ids("可以这样理解 [C1]，同时参考 [C2] 和 [C1]。") == (
        "C1",
        "C2",
    )


def test_validate_answer_citations_passes() -> None:
    pack = build_pack()

    result = validate_answer_citations(
        answer="试用期不得超过一个月 [C1]。",
        context_pack=pack,
        require_citation=True,
    )

    assert result.passed is True
    assert result.used_citations == ("C1",)
    assert result.invalid_citations == ()


def test_validate_answer_citations_rejects_missing() -> None:
    pack = build_pack()

    result = validate_answer_citations(
        answer="试用期不得超过一个月。",
        context_pack=pack,
        require_citation=True,
    )

    assert result.passed is False


def test_validate_answer_citations_rejects_invalid() -> None:
    pack = build_pack()

    result = validate_answer_citations(
        answer="试用期不得超过一个月 [C9]。",
        context_pack=pack,
        require_citation=True,
    )

    assert result.passed is False
    assert result.invalid_citations == ("C9",)


def test_ensure_citation_policy_appends_fallback() -> None:
    pack = build_pack()

    answer = ensure_citation_policy(
        answer="试用期最长限制应依据现行法律判断。",
        context_pack=pack,
        settings=AnswerSettings(
            require_citation=True,
            auto_append_fallback_citation=True,
        ),
    )

    assert "[C1]" in answer
    assert "不构成正式法律意见" in answer
