import hashlib

import numpy as np
import pytest

from legal_rag.search.bulk_indexer import (
    ElasticsearchBulkIndexError,
    build_bulk_actions,
    build_elasticsearch_document,
)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def base_chunk() -> dict[str, object]:
    retrieval_text = "中华人民共和国劳动合同法 第十九条 试用期规定"

    return {
        "chunk_id": "chunk-001",
        "document_id": "doc-001",
        "source_record_id": "law-001",
        "chunk_index": 0,
        "dataset_partition": "current_core",
        "jurisdiction_level": "national",
        "region_name": "全国",
        "law_type": "法律",
        "status": "effective",
        "raw_status": "有效",
        "document_form": "consolidated_text",
        "chunk_type": "article",
        "parser_route": "standard",
        "version_group_id": "vg-001",
        "is_latest": True,
        "title": "中华人民共和国劳动合同法",
        "canonical_title": "中华人民共和国劳动合同法",
        "office": "全国人民代表大会常务委员会",
        "chapter_title": "第二章 劳动合同的订立",
        "section_title": "",
        "article_heading": "第十九条",
        "article_number": "第十九条",
        "article_order": 19,
        "publish_date": "2012-12-28",
        "effective_date_candidate": "2013-07-01",
        "expiry_field_interpretation": "effective_date_candidate",
        "content": "试用期不得随意延长。",
        "retrieval_text": retrieval_text,
        "content_hash": sha256_text("试用期不得随意延长。"),
        "source_url": "https://example.test/law",
    }


def base_row() -> dict[str, object]:
    retrieval_text = "中华人民共和国劳动合同法 第十九条 试用期规定"

    return {
        "row_index": 0,
        "chunk_id": "chunk-001",
        "document_id": "doc-001",
        "content_hash": sha256_text("试用期不得随意延长。"),
        "retrieval_text_hash": sha256_text(retrieval_text),
    }


def test_build_elasticsearch_document() -> None:
    document = build_elasticsearch_document(
        chunk=base_chunk(),
        row=base_row(),
        vector=np.ones(
            4,
            dtype=np.float32,
        ),
        expected_partition="current_core",
        expected_dimension=4,
        indexed_at_utc=("2026-01-01T00:00:00+00:00"),
    )

    assert document["chunk_id"] == "chunk-001"

    assert document["dataset_partition"] == "current_core"

    assert document["article_number"] == "第十九条"

    assert document["row_index"] == 0

    assert len(document["embedding"]) == 4


def test_reject_chunk_id_mismatch() -> None:
    row = base_row()

    row["chunk_id"] = "other"

    with pytest.raises(
        ElasticsearchBulkIndexError,
        match="chunk_id 不一致",
    ):
        build_elasticsearch_document(
            chunk=base_chunk(),
            row=row,
            vector=np.ones(
                4,
                dtype=np.float32,
            ),
            expected_partition="current_core",
            expected_dimension=4,
            indexed_at_utc=("2026-01-01T00:00:00+00:00"),
        )


def test_reject_vector_dimension_mismatch() -> None:
    with pytest.raises(
        ElasticsearchBulkIndexError,
        match="向量维度不一致",
    ):
        build_elasticsearch_document(
            chunk=base_chunk(),
            row=base_row(),
            vector=np.ones(
                3,
                dtype=np.float32,
            ),
            expected_partition="current_core",
            expected_dimension=4,
            indexed_at_utc=("2026-01-01T00:00:00+00:00"),
        )


def test_build_bulk_actions() -> None:
    document = build_elasticsearch_document(
        chunk=base_chunk(),
        row=base_row(),
        vector=np.ones(
            4,
            dtype=np.float32,
        ),
        expected_partition="current_core",
        expected_dimension=4,
        indexed_at_utc=("2026-01-01T00:00:00+00:00"),
    )

    actions = build_bulk_actions(
        documents=[document],
        index_name="legal-current-write",
    )

    assert len(actions) == 1

    assert actions[0]["_id"] == "chunk-001"

    assert actions[0]["_index"] == "legal-current-write"
