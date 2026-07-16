from __future__ import annotations

import pytest
from langchain_core.embeddings import (
    Embeddings,
)

from legal_rag.embeddings.service import (
    EmbeddingContractError,
    LegalEmbeddingService,
)


class FakeEmbeddings(Embeddings):
    """测试用确定性 Embedding。"""

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        return self._encode(text)

    @staticmethod
    def _encode(
        text: str,
    ) -> list[float]:
        if "劳动" in text or "试用期" in text:
            return [
                1.0,
                0.0,
                0.0,
            ]

        return [
            0.0,
            1.0,
            0.0,
        ]


class WrongCountEmbeddings(Embeddings):
    """故意返回错误文档数量。"""

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        del texts
        return [[1.0, 0.0]]

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        del text
        return [1.0, 0.0]


class InvalidValueEmbeddings(Embeddings):
    """故意返回 NaN。"""

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        return [[float("nan"), 0.0] for _ in texts]

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        del text
        return [
            float("nan"),
            0.0,
        ]


def test_dimension_is_detected() -> None:
    service = LegalEmbeddingService(FakeEmbeddings())

    assert service.dimension == 3


def test_document_count_is_preserved() -> None:
    service = LegalEmbeddingService(FakeEmbeddings())

    vectors = service.embed_documents(
        [
            "劳动合同",
            "机关印章",
        ]
    )

    assert len(vectors) == 2

    assert all(len(vector) == 3 for vector in vectors)


def test_semantic_smoke_test() -> None:
    service = LegalEmbeddingService(FakeEmbeddings())

    result = service.run_smoke_test()

    assert result.dimension == 3

    assert result.semantic_order_correct is True

    assert result.positive_similarity > result.negative_similarity


def test_cosine_similarity() -> None:
    similarity = LegalEmbeddingService.cosine_similarity(
        [1.0, 0.0],
        [1.0, 0.0],
    )

    assert similarity == pytest.approx(1.0)


def test_empty_query_is_rejected() -> None:
    service = LegalEmbeddingService(FakeEmbeddings())

    with pytest.raises(
        ValueError,
        match="查询文本不能为空",
    ):
        service.embed_query("   ")


def test_empty_document_is_rejected() -> None:
    service = LegalEmbeddingService(FakeEmbeddings())

    with pytest.raises(
        ValueError,
        match="不能包含空文本",
    ):
        service.embed_documents(
            [
                "正常文本",
                " ",
            ]
        )


def test_wrong_document_count_is_rejected() -> None:
    service = LegalEmbeddingService(WrongCountEmbeddings())

    with pytest.raises(
        EmbeddingContractError,
        match="返回数量",
    ):
        service.embed_documents(
            [
                "文本一",
                "文本二",
            ]
        )


def test_nan_vector_is_rejected() -> None:
    service = LegalEmbeddingService(InvalidValueEmbeddings())

    with pytest.raises(
        EmbeddingContractError,
        match="NaN 或 Inf",
    ):
        service.embed_query("测试文本")
