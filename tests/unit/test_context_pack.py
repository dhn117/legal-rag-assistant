import pytest
from langchain_core.documents import Document

from legal_rag.context import (
    ContextPackError,
    ContextPackSettings,
    build_context_pack,
    truncate_text,
)


def build_document() -> Document:
    return Document(
        page_content=("第十九条 劳动合同期限三个月以上不满一年的，试用期不得超过一个月。"),
        metadata={
            "chunk_id": "chunk-001",
            "document_id": "doc-001",
            "title": "中华人民共和国劳动合同法",
            "article_number": "第十九条",
            "law_type": "法律",
            "status": "effective",
            "office": "全国人民代表大会常务委员会",
            "publish_date": "2012-12-28",
            "effective_date_candidate": "2013-07-01",
            "source_url": "https://example.test/law",
            "dataset_partition": "current_core",
            "retrieval_channels": [
                "bm25",
                "vector",
            ],
            "retrieval_bm25_rank": 2,
            "retrieval_vector_rank": 1,
            "retrieval_fused_score": 0.032,
            "rerank_score": 0.91,
            "rerank_rank": 1,
            "rerank_original_rank": 2,
        },
    )


def test_truncate_text() -> None:
    text = truncate_text(
        "abcdef",
        max_chars=3,
    )

    assert text.startswith("abc")
    assert "内容已截断" in text


def test_build_context_pack() -> None:
    settings = ContextPackSettings(
        max_items=5,
        max_chars_per_item=1000,
        citation_prefix="C",
    )

    pack = build_context_pack(
        query="劳动合同试用期最长多久",
        documents=[
            build_document(),
        ],
        settings=settings,
    )

    payload = pack.to_dict()

    assert payload["query"] == "劳动合同试用期最长多久"
    assert payload["evidence_count"] == 1

    evidence = payload["evidence"][0]

    assert evidence["citation_id"] == "C1"
    assert evidence["title"] == "中华人民共和国劳动合同法"
    assert evidence["article_number"] == "第十九条"
    assert evidence["rerank_score"] == 0.91

    prompt_context = pack.to_prompt_context()

    assert "[C1] 中华人民共和国劳动合同法" in prompt_context
    assert "只能依据【可用法律证据】回答" in prompt_context
    assert "试用期不得超过一个月" in prompt_context


def test_empty_documents_rejected() -> None:
    with pytest.raises(
        ContextPackError,
        match="documents 不能为空",
    ):
        build_context_pack(
            query="劳动合同试用期最长多久",
            documents=[],
        )


def test_missing_required_metadata_rejected() -> None:
    document = Document(
        page_content="测试内容",
        metadata={
            "chunk_id": "chunk-001",
        },
    )

    with pytest.raises(
        ContextPackError,
        match="document_id",
    ):
        build_context_pack(
            query="劳动合同试用期最长多久",
            documents=[
                document,
            ],
        )
