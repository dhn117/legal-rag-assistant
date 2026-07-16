from pathlib import Path

from langchain_core.documents import Document

from legal_rag.reranking.config import (
    RerankerSettings,
)
from legal_rag.reranking.service import (
    LegalTransformersReranker,
    validate_reranker_model_artifacts,
)


class FakePredictModel:
    def predict(
        self,
        pairs: list[tuple[str, str]],
        *,
        batch_size: int,
        show_progress_bar: bool,
    ) -> list[float]:
        assert batch_size == 2
        assert show_progress_bar is False
        assert len(pairs) == 3

        return [
            0.1,
            0.9,
            0.4,
        ]


def test_validate_reranker_model_artifacts(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "reranker"
    model_path.mkdir()

    (model_path / "config.json").write_text(
        "{}",
        encoding="utf-8",
    )

    (model_path / "model.safetensors").write_bytes(b"test")

    (model_path / "tokenizer.json").write_text(
        "{}",
        encoding="utf-8",
    )

    settings = RerankerSettings(
        model_source=("AI-ModelScope/bge-reranker-v2-m3"),
        model_path=model_path,
    )

    report = validate_reranker_model_artifacts(settings)

    assert report.passed is True
    assert report.config_exists is True

    assert report.weight_files == ("model.safetensors",)

    assert report.tokenizer_files == ("tokenizer.json",)


def test_reranker_reorders_documents() -> None:
    settings = RerankerSettings(
        batch_size=2,
        final_top_k=2,
    )

    reranker = LegalTransformersReranker(
        model=FakePredictModel(),
        tokenizer=None,
        settings=settings,
    )

    documents = [
        Document(
            page_content="第一段",
            metadata={"chunk_id": "chunk-1"},
        ),
        Document(
            page_content="第二段",
            metadata={"chunk_id": "chunk-2"},
        ),
        Document(
            page_content="第三段",
            metadata={"chunk_id": "chunk-3"},
        ),
    ]

    reranked = reranker.rerank(
        query="测试问题",
        documents=documents,
    )

    assert len(reranked) == 2

    assert reranked[0].metadata["chunk_id"] == "chunk-2"

    assert reranked[0].metadata["rerank_rank"] == 1

    assert reranked[0].metadata["rerank_original_rank"] == 2

    assert reranked[0].metadata["rerank_score"] == 0.9


def test_reranker_empty_documents() -> None:
    settings = RerankerSettings(
        final_top_k=2,
    )

    reranker = LegalTransformersReranker(
        model=FakePredictModel(),
        tokenizer=None,
        settings=settings,
    )

    assert (
        reranker.rerank(
            query="测试问题",
            documents=[],
        )
        == []
    )
