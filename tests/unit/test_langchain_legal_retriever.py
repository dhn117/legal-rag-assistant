from langchain_core.documents import Document

from legal_rag.search.langchain_adapter import (
    LegalHybridLangChainRetriever,
    fused_hit_to_document,
)
from legal_rag.search.retriever import (
    FusedSearchHit,
    HybridSearchResult,
    LegalSearchFilters,
)


def build_fused_hit() -> FusedSearchHit:
    return FusedSearchHit(
        chunk_id="chunk-001",
        document_id="doc-001",
        source={
            "chunk_id": "chunk-001",
            "document_id": "doc-001",
            "dataset_partition": "current_core",
            "status": "effective",
            "title": "中华人民共和国劳动合同法",
            "article_number": "第十九条",
            "retrieval_text": ("第十九条 劳动合同期限三个月以上不满一年的，试用期不得超过一个月。"),
            "source_url": "https://example.test/law",
            "metadata": {"parser_route": "standard"},
        },
        fused_score=0.032,
        bm25_rank=2,
        vector_rank=1,
        bm25_score=12.3,
        vector_score=0.91,
        channels=("bm25", "vector"),
    )


def test_fused_hit_to_document() -> None:
    document = fused_hit_to_document(build_fused_hit())

    assert isinstance(
        document,
        Document,
    )

    assert "试用期不得超过一个月" in document.page_content

    assert document.metadata["chunk_id"] == "chunk-001"

    assert document.metadata["document_id"] == "doc-001"

    assert document.metadata["title"] == "中华人民共和国劳动合同法"

    assert document.metadata["retrieval_bm25_rank"] == 2

    assert document.metadata["retrieval_vector_rank"] == 1

    assert document.metadata["retrieval_channels"] == ["bm25", "vector"]


class FakeEmbeddingModel:
    def embed_query(
        self,
        query: str,
    ) -> list[float]:
        assert query == "劳动合同试用期"

        return [0.1, 0.2, 0.3]


class FakeHybridRetriever:
    def hybrid_search(
        self,
        *,
        query: str,
        query_vector: list[float],
        filters: LegalSearchFilters,
    ) -> HybridSearchResult:
        assert query == "劳动合同试用期"
        assert query_vector == [0.1, 0.2, 0.3]
        assert filters.dataset_partitions == ("current_core",)

        return HybridSearchResult(
            query=query,
            filters=filters,
            bm25_hits=(),
            vector_hits=(),
            fused_hits=(build_fused_hit(),),
        )


def test_langchain_retriever_invoke() -> None:
    retriever = LegalHybridLangChainRetriever(
        hybrid_retriever=FakeHybridRetriever(),
        embedding_model=FakeEmbeddingModel(),
        filters=LegalSearchFilters(
            dataset_partitions=("current_core",),
            statuses=("effective",),
        ),
    )

    documents = retriever.invoke("劳动合同试用期")

    assert len(documents) == 1

    assert isinstance(
        documents[0],
        Document,
    )

    assert documents[0].metadata["dataset_partition"] == "current_core"
