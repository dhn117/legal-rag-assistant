from legal_rag.search.retriever import (
    LegalSearchFilters,
    SearchHit,
    reciprocal_rank_fusion,
)


def test_filter_to_elasticsearch_filters() -> None:
    filters = LegalSearchFilters(
        dataset_partitions=("current_core",),
        statuses=("effective",),
        jurisdiction_levels=("national",),
        law_types=("法律",),
        document_forms=("consolidated_text",),
        title_keywords=("劳动合同法",),
    )

    clauses = filters.to_elasticsearch_filters()

    assert {
        "terms": {
            "dataset_partition": [
                "current_core",
            ]
        }
    } in clauses

    assert {
        "terms": {
            "status": [
                "effective",
            ]
        }
    } in clauses

    assert {"match": {"title": "劳动合同法"}} in clauses


def test_rrf_fusion_merges_duplicate_chunk() -> None:
    bm25_hits = [
        SearchHit(
            chunk_id="chunk-1",
            document_id="doc-1",
            source={
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
            },
            score=10.0,
            rank=1,
            channel="bm25",
        ),
        SearchHit(
            chunk_id="chunk-2",
            document_id="doc-2",
            source={
                "chunk_id": "chunk-2",
                "document_id": "doc-2",
            },
            score=9.0,
            rank=2,
            channel="bm25",
        ),
    ]

    vector_hits = [
        SearchHit(
            chunk_id="chunk-1",
            document_id="doc-1",
            source={
                "chunk_id": "chunk-1",
                "document_id": "doc-1",
            },
            score=0.9,
            rank=1,
            channel="vector",
        ),
        SearchHit(
            chunk_id="chunk-3",
            document_id="doc-3",
            source={
                "chunk_id": "chunk-3",
                "document_id": "doc-3",
            },
            score=0.8,
            rank=2,
            channel="vector",
        ),
    ]

    fused = reciprocal_rank_fusion(
        bm25_hits=bm25_hits,
        vector_hits=vector_hits,
        rrf_k=60,
        top_k=10,
    )

    assert fused[0].chunk_id == "chunk-1"
    assert fused[0].bm25_rank == 1
    assert fused[0].vector_rank == 1
    assert fused[0].channels == (
        "bm25",
        "vector",
    )

    assert {hit.chunk_id for hit in fused} == {
        "chunk-1",
        "chunk-2",
        "chunk-3",
    }


def test_rrf_respects_top_k() -> None:
    bm25_hits = [
        SearchHit(
            chunk_id=f"chunk-{index}",
            document_id=f"doc-{index}",
            source={
                "chunk_id": f"chunk-{index}",
                "document_id": f"doc-{index}",
            },
            score=float(100 - index),
            rank=index,
            channel="bm25",
        )
        for index in range(1, 6)
    ]

    fused = reciprocal_rank_fusion(
        bm25_hits=bm25_hits,
        vector_hits=[],
        rrf_k=60,
        top_k=3,
    )

    assert len(fused) == 3
