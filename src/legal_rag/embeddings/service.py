from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from langchain_core.embeddings import (
    Embeddings,
)


class EmbeddingContractError(RuntimeError):
    """Embedding 输出违反项目接口约束。"""


@dataclass(frozen=True)
class EmbeddingSmokeResult:
    """Embedding 语义冒烟测试结果。"""

    dimension: int

    query_norm: float
    positive_document_norm: float
    negative_document_norm: float

    positive_similarity: float
    negative_similarity: float

    semantic_order_correct: bool

    def as_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "query_norm": self.query_norm,
            "positive_document_norm": (self.positive_document_norm),
            "negative_document_norm": (self.negative_document_norm),
            "positive_similarity": (self.positive_similarity),
            "negative_similarity": (self.negative_similarity),
            "semantic_order_correct": (self.semantic_order_correct),
        }


class LegalEmbeddingService:
    """法律 RAG 的统一 Embedding 服务。

    上层业务只依赖 LangChain Embeddings 接口，
    不直接依赖 SentenceTransformer。
    """

    def __init__(
        self,
        embeddings: Embeddings,
    ) -> None:
        self._embeddings = embeddings
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        """运行时探测 Embedding 向量维度。"""

        if self._dimension is None:
            self.embed_query("法律向量维度探测")

        if self._dimension is None:
            raise EmbeddingContractError("无法确定 Embedding 向量维度")

        return self._dimension

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        """编码单条查询文本。"""

        normalized_text = text.strip()

        if not normalized_text:
            raise ValueError("查询文本不能为空")

        vector = self._embeddings.embed_query(normalized_text)

        self._validate_vector(vector)

        return vector

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """批量编码文档文本。"""

        if not texts:
            return []

        normalized_texts = [text.strip() for text in texts]

        if any(not text for text in normalized_texts):
            raise ValueError("文档列表中不能包含空文本")

        vectors = self._embeddings.embed_documents(normalized_texts)

        if len(vectors) != len(texts):
            raise EmbeddingContractError(
                f"Embedding 返回数量与输入文本数量不一致：输入 {len(texts)}，输出 {len(vectors)}"
            )

        for vector in vectors:
            self._validate_vector(vector)

        return vectors

    def _validate_vector(
        self,
        vector: list[float],
    ) -> None:
        """检查空向量、异常值和维度一致性。"""

        if not vector:
            raise EmbeddingContractError("Embedding 返回了空向量")

        if any(not math.isfinite(value) for value in vector):
            raise EmbeddingContractError("Embedding 向量包含 NaN 或 Inf")

        current_dimension = len(vector)

        if self._dimension is None:
            self._dimension = current_dimension
            return

        if current_dimension != self._dimension:
            raise EmbeddingContractError(
                f"Embedding 向量维度不一致：期望 {self._dimension}，实际 {current_dimension}"
            )

    @staticmethod
    def vector_norm(
        vector: list[float],
    ) -> float:
        """计算向量 L2 范数。"""

        return math.sqrt(sum(value * value for value in vector))

    @classmethod
    def cosine_similarity(
        cls,
        left: list[float],
        right: list[float],
    ) -> float:
        """计算两个向量的余弦相似度。"""

        if len(left) != len(right):
            raise ValueError("计算相似度的向量维度不一致")

        left_norm = cls.vector_norm(left)
        right_norm = cls.vector_norm(right)

        if left_norm == 0.0 or right_norm == 0.0:
            raise ValueError("不能计算零向量的相似度")

        dot_product = sum(
            left_value * right_value
            for left_value, right_value in zip(
                left,
                right,
                strict=True,
            )
        )

        return dot_product / (left_norm * right_norm)

    def run_smoke_test(
        self,
    ) -> EmbeddingSmokeResult:
        """运行最小法律语义正确性测试。"""

        query = "用人单位可以与劳动者约定多长时间的试用期？"

        positive_document = "劳动合同期限不同，依法可以约定的试用期最长期限也不同。"

        negative_document = "国家机关印章的规格、式样和制发程序，按照印章管理规定执行。"

        query_vector = self.embed_query(query)

        document_vectors = self.embed_documents(
            [
                positive_document,
                negative_document,
            ]
        )

        positive_vector = document_vectors[0]
        negative_vector = document_vectors[1]

        positive_similarity = self.cosine_similarity(
            query_vector,
            positive_vector,
        )

        negative_similarity = self.cosine_similarity(
            query_vector,
            negative_vector,
        )

        return EmbeddingSmokeResult(
            dimension=len(query_vector),
            query_norm=self.vector_norm(query_vector),
            positive_document_norm=(self.vector_norm(positive_vector)),
            negative_document_norm=(self.vector_norm(negative_vector)),
            positive_similarity=(positive_similarity),
            negative_similarity=(negative_similarity),
            semantic_order_correct=(positive_similarity > negative_similarity),
        )
