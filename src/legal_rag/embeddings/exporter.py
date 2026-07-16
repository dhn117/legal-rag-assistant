from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, cast

import numpy as np
from langchain_core.documents import Document

from legal_rag.embeddings.documents import (
    chunk_to_document,
    document_to_row_mapping,
)
from legal_rag.embeddings.service import LegalEmbeddingService

SCHEMA_VERSION = "1.0"
VECTOR_DTYPE = "float32"


class EmbeddingExportError(RuntimeError):
    """离线 Embedding 导出失败。"""


@dataclass(frozen=True)
class JsonlSourceInfo:
    """JSONL 源文件信息。"""

    record_count: int
    sha256: str


@dataclass(frozen=True)
class EmbeddingExportResult:
    """Embedding 导出结果。"""

    output_dir: Path
    source_record_count: int
    embedded_record_count: int
    dimension: int
    resumed_from_row: int
    elapsed_seconds: float
    throughput_texts_per_second: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "output_dir": str(self.output_dir),
            "source_record_count": (self.source_record_count),
            "embedded_record_count": (self.embedded_record_count),
            "dimension": self.dimension,
            "resumed_from_row": (self.resumed_from_row),
            "elapsed_seconds": (self.elapsed_seconds),
            "throughput_texts_per_second": (self.throughput_texts_per_second),
        }


def utc_now_iso() -> str:
    """返回 UTC ISO 时间。"""

    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    """计算文件 SHA256。"""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(8 * 1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def inspect_jsonl_source(
    path: Path,
) -> JsonlSourceInfo:
    """统计 JSONL 非空记录数量并计算文件哈希。"""

    if not path.is_file():
        raise FileNotFoundError(f"Chunk 文件不存在：{path}")

    digest = hashlib.sha256()
    record_count = 0

    with path.open("rb") as file:
        for raw_line in file:
            digest.update(raw_line)

            if raw_line.strip():
                record_count += 1

    if record_count == 0:
        raise EmbeddingExportError(f"Chunk 文件为空：{path}")

    return JsonlSourceInfo(
        record_count=record_count,
        sha256=digest.hexdigest(),
    )


def load_json_object(
    path: Path,
) -> dict[str, Any]:
    """读取 JSON 对象。"""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EmbeddingExportError(f"JSON 文件格式错误：{path}") from exc

    if not isinstance(payload, dict):
        raise EmbeddingExportError(f"JSON 文件不是对象：{path}")

    return cast(
        dict[str, Any],
        payload,
    )


def atomic_write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    """通过临时文件原子写入 JSON。"""

    temp_path = path.with_name(f"{path.name}.tmp")

    temp_path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    os.replace(
        temp_path,
        path,
    )


def iter_chunk_documents(
    source_path: Path,
    *,
    skip_records: int = 0,
) -> Iterator[tuple[int, dict[str, Any], Document]]:
    """流式读取 Chunk 并转换为 LangChain Document。"""

    if skip_records < 0:
        raise ValueError("skip_records 不能小于 0")

    record_index = 0

    with source_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            if not line.strip():
                continue

            current_index = record_index
            record_index += 1

            if current_index < skip_records:
                continue

            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise EmbeddingExportError(
                    f"{source_path} 第 {line_number} 行不是有效 JSON"
                ) from exc

            if not isinstance(
                payload,
                dict,
            ):
                raise EmbeddingExportError(f"{source_path} 第 {line_number} 行不是 JSON 对象")

            chunk = cast(
                dict[str, Any],
                payload,
            )

            document = chunk_to_document(chunk)

            yield (
                current_index,
                chunk,
                document,
            )


def build_contract(
    *,
    source_path: Path,
    source_info: JsonlSourceInfo,
    model_manifest_path: Path,
    model_manifest_sha256: str,
    model_path: Path,
    dimension: int,
    normalize_embeddings: bool,
) -> dict[str, Any]:
    """创建向量产物与输入数据之间的契约。"""

    return {
        "schema_version": (SCHEMA_VERSION),
        "source_path": str(source_path.resolve()),
        "source_sha256": (source_info.sha256),
        "source_record_count": (source_info.record_count),
        "model_manifest_path": str(model_manifest_path.resolve()),
        "model_manifest_sha256": (model_manifest_sha256),
        "model_path": str(model_path.resolve()),
        "dimension": dimension,
        "dtype": VECTOR_DTYPE,
        "normalize_embeddings": (normalize_embeddings),
    }


def validate_resume_contract(
    actual: dict[str, Any],
    expected: dict[str, Any],
) -> None:
    """验证断点与当前运行配置完全一致。"""

    if actual != expected:
        raise EmbeddingExportError(
            "断点文件与当前运行参数不一致。"
            "Chunk、模型、维度或归一化配置"
            "可能已经发生变化。"
            "确认后使用 --reset 重新生成。"
        )


def _commit_checkpoint(
    *,
    matrix: np.memmap,
    rows_file: BinaryIO,
    checkpoint_path: Path,
    contract: dict[str, Any],
    next_row: int,
    started_at: str,
) -> None:
    """持久化矩阵、行映射和断点信息。"""

    matrix.flush()

    rows_file.flush()

    os.fsync(rows_file.fileno())

    checkpoint_payload = {
        "schema_version": (SCHEMA_VERSION),
        "contract": contract,
        "next_row": next_row,
        "rows_file_size": (rows_file.tell()),
        "started_at_utc": (started_at),
        "updated_at_utc": (utc_now_iso()),
    }

    atomic_write_json(
        checkpoint_path,
        checkpoint_payload,
    )


def _encode_batch(
    *,
    service: LegalEmbeddingService,
    documents: list[Document],
    row_indexes: list[int],
    dimension: int,
    expected_next_row: int,
    matrix: np.memmap,
    rows_file: BinaryIO,
) -> int:
    """编码一个批次并返回下一行号。"""

    if not documents:
        return expected_next_row

    if len(documents) != len(row_indexes):
        raise EmbeddingExportError("批次文档数量与行号数量不一致")

    start_row = row_indexes[0]

    end_row = row_indexes[-1] + 1

    if start_row != expected_next_row:
        raise EmbeddingExportError(
            f"向量写入行号不连续：期望 {expected_next_row}，实际 {start_row}"
        )

    expected_indexes = list(
        range(
            start_row,
            end_row,
        )
    )

    if row_indexes != expected_indexes:
        raise EmbeddingExportError("批次内部行号不连续")

    texts = [document.page_content for document in documents]

    vectors = service.embed_documents(texts)

    array = np.asarray(
        vectors,
        dtype=np.float32,
    )

    expected_shape = (
        len(documents),
        dimension,
    )

    if array.shape != expected_shape:
        raise EmbeddingExportError(f"批次向量形状异常：期望 {expected_shape}，实际 {array.shape}")

    matrix[start_row:end_row] = array

    for row_index, document in zip(
        row_indexes,
        documents,
        strict=True,
    ):
        mapping = document_to_row_mapping(
            document,
            row_index,
        )

        encoded_line = (
            json.dumps(
                mapping,
                ensure_ascii=False,
            )
            + "\n"
        ).encode("utf-8")

        rows_file.write(encoded_line)

    return end_row


def run_embedding_export(
    *,
    service: LegalEmbeddingService,
    source_path: Path,
    output_dir: Path,
    model_manifest_path: Path,
    model_path: Path,
    normalize_embeddings: bool,
    batch_size: int,
    checkpoint_every_batches: int = 25,
    progress_every: int = 1000,
    reset: bool = False,
) -> EmbeddingExportResult:
    """流式生成向量文件。

    最终目录：

        output_dir/
            vectors.npy
            rows.jsonl
            manifest.json

    临时断点目录：

        output_dir.staging/
            vectors.npy
            rows.jsonl
            checkpoint.json
    """

    if batch_size <= 0:
        raise ValueError("batch_size 必须大于 0")

    if checkpoint_every_batches <= 0:
        raise ValueError("checkpoint_every_batches 必须大于 0")

    source_path = source_path.expanduser().resolve()

    output_dir = output_dir.expanduser().resolve()

    model_manifest_path = model_manifest_path.expanduser().resolve()

    model_path = model_path.expanduser().resolve()

    staging_dir = output_dir.with_name(f"{output_dir.name}.staging")

    if reset:
        if output_dir.exists():
            shutil.rmtree(output_dir)

        if staging_dir.exists():
            shutil.rmtree(staging_dir)

    if output_dir.exists():
        raise FileExistsError(f"最终向量目录已经存在：{output_dir}。需要重建时使用 --reset。")

    if not model_manifest_path.is_file():
        raise FileNotFoundError(f"模型清单不存在：{model_manifest_path}")

    output_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_info = inspect_jsonl_source(source_path)

    model_manifest_sha256 = sha256_file(model_manifest_path)

    dimension = service.dimension

    contract = build_contract(
        source_path=source_path,
        source_info=source_info,
        model_manifest_path=(model_manifest_path),
        model_manifest_sha256=(model_manifest_sha256),
        model_path=model_path,
        dimension=dimension,
        normalize_embeddings=(normalize_embeddings),
    )

    vectors_path = staging_dir / "vectors.npy"

    rows_path = staging_dir / "rows.jsonl"

    checkpoint_path = staging_dir / "checkpoint.json"

    resumed_from_row = 0
    started_at = utc_now_iso()

    if staging_dir.exists():
        if not checkpoint_path.is_file():
            raise EmbeddingExportError(
                "发现 staging 目录但没有 checkpoint.json。确认临时数据无用后使用 --reset。"
            )

        if not vectors_path.is_file():
            raise EmbeddingExportError("断点目录缺少 vectors.npy")

        if not rows_path.is_file():
            raise EmbeddingExportError("断点目录缺少 rows.jsonl")

        checkpoint = load_json_object(checkpoint_path)

        actual_contract = checkpoint.get("contract")

        if not isinstance(
            actual_contract,
            dict,
        ):
            raise EmbeddingExportError("checkpoint 缺少 contract")

        validate_resume_contract(
            cast(
                dict[str, Any],
                actual_contract,
            ),
            contract,
        )

        resumed_from_row = int(
            checkpoint.get(
                "next_row",
                0,
            )
        )

        rows_file_size = int(
            checkpoint.get(
                "rows_file_size",
                0,
            )
        )

        started_at = str(
            checkpoint.get(
                "started_at_utc",
                started_at,
            )
        )

        if not (0 <= resumed_from_row <= source_info.record_count):
            raise EmbeddingExportError("checkpoint 的 next_row 超出合法范围")

        actual_rows_file_size = rows_path.stat().st_size

        if rows_file_size < 0 or rows_file_size > actual_rows_file_size:
            raise EmbeddingExportError("checkpoint 的 rows_file_size 超出合法范围")

        with rows_path.open("r+b") as resume_rows_file:
            resume_rows_file.truncate(rows_file_size)

        vector_matrix = cast(
            np.memmap,
            np.load(
                vectors_path,
                mmap_mode="r+",
                allow_pickle=False,
            ),
        )

        expected_matrix_shape = (
            source_info.record_count,
            dimension,
        )

        if vector_matrix.shape != expected_matrix_shape:
            raise EmbeddingExportError(f"断点向量矩阵形状不一致：{vector_matrix.shape}")

        if str(vector_matrix.dtype) != VECTOR_DTYPE:
            raise EmbeddingExportError(f"断点向量 dtype 不一致：{vector_matrix.dtype}")

        print(f"检测到断点，将从第 {resumed_from_row} 行继续。")

    else:
        staging_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        vector_matrix = np.lib.format.open_memmap(
            vectors_path,
            mode="w+",
            dtype=np.float32,
            shape=(
                source_info.record_count,
                dimension,
            ),
        )

        rows_path.touch()

        initial_checkpoint = {
            "schema_version": (SCHEMA_VERSION),
            "contract": contract,
            "next_row": 0,
            "rows_file_size": 0,
            "started_at_utc": (started_at),
            "updated_at_utc": (utc_now_iso()),
        }

        atomic_write_json(
            checkpoint_path,
            initial_checkpoint,
        )

    run_started = time.perf_counter()

    next_row = resumed_from_row

    last_reported_row = resumed_from_row

    batches_since_checkpoint = 0

    batch_documents: list[Document] = []

    batch_indexes: list[int] = []

    try:
        with rows_path.open("ab") as append_rows_file:
            for (
                row_index,
                _chunk,
                document,
            ) in iter_chunk_documents(
                source_path,
                skip_records=(resumed_from_row),
            ):
                batch_indexes.append(row_index)

                batch_documents.append(document)

                if len(batch_documents) >= batch_size:
                    next_row = _encode_batch(
                        service=service,
                        documents=(batch_documents),
                        row_indexes=(batch_indexes),
                        dimension=dimension,
                        expected_next_row=(next_row),
                        matrix=(vector_matrix),
                        rows_file=(append_rows_file),
                    )

                    batch_documents.clear()
                    batch_indexes.clear()

                    batches_since_checkpoint += 1

                    if batches_since_checkpoint >= checkpoint_every_batches:
                        _commit_checkpoint(
                            matrix=(vector_matrix),
                            rows_file=(append_rows_file),
                            checkpoint_path=(checkpoint_path),
                            contract=contract,
                            next_row=next_row,
                            started_at=(started_at),
                        )

                        batches_since_checkpoint = 0

                if progress_every > 0 and next_row - last_reported_row >= progress_every:
                    elapsed = time.perf_counter() - run_started

                    speed = (next_row - resumed_from_row) / elapsed if elapsed > 0 else 0.0

                    print(
                        "已完成："
                        f"{next_row}/"
                        f"{source_info.record_count}，"
                        "本次平均："
                        f"{speed:.2f} texts/s",
                        flush=True,
                    )

                    last_reported_row = next_row

            if batch_documents:
                next_row = _encode_batch(
                    service=service,
                    documents=(batch_documents),
                    row_indexes=(batch_indexes),
                    dimension=dimension,
                    expected_next_row=(next_row),
                    matrix=vector_matrix,
                    rows_file=(append_rows_file),
                )

                batch_documents.clear()
                batch_indexes.clear()

            _commit_checkpoint(
                matrix=vector_matrix,
                rows_file=(append_rows_file),
                checkpoint_path=(checkpoint_path),
                contract=contract,
                next_row=next_row,
                started_at=started_at,
            )

    except KeyboardInterrupt:
        print(
            "\n收到中断信号。最后一次已提交的断点已保留，重新运行相同命令即可继续。",
            flush=True,
        )

        raise

    finally:
        vector_matrix.flush()

    if next_row != source_info.record_count:
        raise EmbeddingExportError(
            f"导出完成后的记录数不一致：期望 {source_info.record_count}，实际 {next_row}"
        )

    del vector_matrix

    elapsed_seconds = time.perf_counter() - run_started

    embedded_this_run = next_row - resumed_from_row

    throughput = embedded_this_run / elapsed_seconds if elapsed_seconds > 0 else 0.0

    vectors_sha256 = sha256_file(vectors_path)

    rows_sha256 = sha256_file(rows_path)

    manifest = {
        "schema_version": (SCHEMA_VERSION),
        "status": "complete",
        "created_at_utc": (started_at),
        "completed_at_utc": (utc_now_iso()),
        "contract": contract,
        "artifact_files": {
            "vectors": {
                "path": "vectors.npy",
                "sha256": (vectors_sha256),
                "shape": [
                    source_info.record_count,
                    dimension,
                ],
                "dtype": (VECTOR_DTYPE),
            },
            "rows": {
                "path": "rows.jsonl",
                "sha256": (rows_sha256),
                "record_count": (source_info.record_count),
            },
        },
        "runtime": {
            "batch_size": (batch_size),
            "checkpoint_every_batches": (checkpoint_every_batches),
            "resumed_from_row": (resumed_from_row),
            "embedded_this_run": (embedded_this_run),
            "elapsed_seconds": round(
                elapsed_seconds,
                3,
            ),
            "throughput_texts_per_second": (
                round(
                    throughput,
                    3,
                )
            ),
        },
    }

    manifest_path = staging_dir / "manifest.json"

    atomic_write_json(
        manifest_path,
        manifest,
    )

    checkpoint_path.unlink(missing_ok=True)

    os.replace(
        staging_dir,
        output_dir,
    )

    return EmbeddingExportResult(
        output_dir=output_dir,
        source_record_count=(source_info.record_count),
        embedded_record_count=(next_row),
        dimension=dimension,
        resumed_from_row=(resumed_from_row),
        elapsed_seconds=round(
            elapsed_seconds,
            3,
        ),
        throughput_texts_per_second=(
            round(
                throughput,
                3,
            )
        ),
    )
