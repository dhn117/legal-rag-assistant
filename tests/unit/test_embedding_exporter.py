from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from langchain_core.embeddings import (
    Embeddings,
)

from legal_rag.embeddings.artifact_validator import (
    validate_embedding_artifacts,
)
from legal_rag.embeddings.exporter import (
    run_embedding_export,
)
from legal_rag.embeddings.service import (
    LegalEmbeddingService,
)


class FakeEmbeddings(Embeddings):
    """输出固定四维归一化向量。"""

    def embed_query(
        self,
        text: str,
    ) -> list[float]:
        del text

        return [
            1.0,
            0.0,
            0.0,
            0.0,
        ]

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        vectors = []

        for index, _text in enumerate(texts):
            if index % 2 == 0:
                vectors.append(
                    [
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                    ]
                )
            else:
                vectors.append(
                    [
                        0.0,
                        1.0,
                        0.0,
                        0.0,
                    ]
                )

        return vectors


class FailingEmbeddings(FakeEmbeddings):
    def __init__(
        self,
        successful_calls: int,
    ) -> None:
        self.successful_calls = successful_calls
        self.calls = 0

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        self.calls += 1

        if self.calls > self.successful_calls:
            raise RuntimeError("模拟中断")

        return super().embed_documents(texts)


def write_chunks(
    path: Path,
    count: int,
) -> None:
    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for index in range(count):
            row = {
                "chunk_id": (f"chk_{index:03d}"),
                "document_id": (f"doc_{index:03d}"),
                "title": f"测试法 {index}",
                "content_hash": (f"hash_{index:03d}"),
                "retrieval_text": (f"《测试法》\n第{index}条 测试正文。"),
                "dataset_partition": ("current_core"),
                "source_url": ("https://example.test"),
            }

            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )


def test_export_resume_and_validate(
    tmp_path: Path,
) -> None:
    source_path = tmp_path / "chunks.jsonl"

    output_dir = tmp_path / "embeddings"

    model_dir = tmp_path / "model"

    model_manifest_path = tmp_path / "model_manifest.json"

    model_dir.mkdir()

    model_manifest_path.write_text(
        json.dumps(
            {
                "model": "fake",
            }
        ),
        encoding="utf-8",
    )

    write_chunks(
        source_path,
        count=5,
    )

    failing_service = LegalEmbeddingService(FailingEmbeddings(successful_calls=1))

    with pytest.raises(
        RuntimeError,
        match="模拟中断",
    ):
        run_embedding_export(
            service=failing_service,
            source_path=source_path,
            output_dir=output_dir,
            model_manifest_path=(model_manifest_path),
            model_path=model_dir,
            normalize_embeddings=True,
            batch_size=2,
            checkpoint_every_batches=1,
            progress_every=0,
        )

    staging_dir = output_dir.with_name(f"{output_dir.name}.staging")

    checkpoint_path = staging_dir / "checkpoint.json"

    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))

    assert checkpoint["next_row"] == 2

    normal_service = LegalEmbeddingService(FakeEmbeddings())

    result = run_embedding_export(
        service=normal_service,
        source_path=source_path,
        output_dir=output_dir,
        model_manifest_path=(model_manifest_path),
        model_path=model_dir,
        normalize_embeddings=True,
        batch_size=2,
        checkpoint_every_batches=1,
        progress_every=0,
    )

    assert result.resumed_from_row == 2
    assert result.embedded_record_count == 5

    assert output_dir.is_dir()
    assert not staging_dir.exists()

    vectors = np.load(
        output_dir / "vectors.npy",
        allow_pickle=False,
    )

    assert vectors.shape == (5, 4)

    validation = validate_embedding_artifacts(
        source_path=source_path,
        artifact_dir=output_dir,
        model_manifest_path=(model_manifest_path),
    )

    assert validation["passed"] is True
