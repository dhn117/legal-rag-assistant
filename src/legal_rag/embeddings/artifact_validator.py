from __future__ import annotations

import json
import math
from collections.abc import Iterator
from itertools import zip_longest
from pathlib import Path
from typing import Any, cast

import numpy as np

from legal_rag.embeddings.documents import (
    sha256_text,
)
from legal_rag.embeddings.exporter import (
    inspect_jsonl_source,
    load_json_object,
    sha256_file,
)


def iter_jsonl_objects(
    path: Path,
) -> Iterator[dict[str, Any]]:
    """逐行读取 JSONL 对象。"""

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            if not line.strip():
                continue

            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{path} 第 {line_number} 行不是有效 JSON") from exc

            if not isinstance(
                payload,
                dict,
            ):
                raise RuntimeError(f"{path} 第 {line_number} 行不是 JSON 对象")

            yield cast(
                dict[str, Any],
                payload,
            )


def validate_embedding_artifacts(
    *,
    source_path: Path,
    artifact_dir: Path,
    model_manifest_path: Path,
    norm_min: float = 0.98,
    norm_max: float = 1.02,
    vector_scan_batch_size: int = 4096,
) -> dict[str, Any]:
    """验证离线 Embedding 产物完整性。"""

    source_path = source_path.expanduser().resolve()

    artifact_dir = artifact_dir.expanduser().resolve()

    model_manifest_path = model_manifest_path.expanduser().resolve()

    vectors_path = artifact_dir / "vectors.npy"

    rows_path = artifact_dir / "rows.jsonl"

    manifest_path = artifact_dir / "manifest.json"

    required_paths = [
        vectors_path,
        rows_path,
        manifest_path,
        model_manifest_path,
    ]

    missing_paths = [str(path) for path in required_paths if not path.is_file()]

    if missing_paths:
        raise FileNotFoundError("缺少向量产物：" + ", ".join(missing_paths))

    if vector_scan_batch_size <= 0:
        raise ValueError("vector_scan_batch_size 必须大于 0")

    if norm_min < 0 or norm_max < norm_min:
        raise ValueError("向量范数范围配置不合法")

    manifest = load_json_object(manifest_path)

    contract = manifest.get("contract")

    if not isinstance(
        contract,
        dict,
    ):
        raise RuntimeError("manifest 缺少 contract")

    contract = cast(
        dict[str, Any],
        contract,
    )

    source_info = inspect_jsonl_source(source_path)

    model_manifest_sha256 = sha256_file(model_manifest_path)

    vectors = np.load(
        vectors_path,
        mmap_mode="r",
        allow_pickle=False,
    )

    expected_count = int(
        contract.get(
            "source_record_count",
            -1,
        )
    )

    expected_dimension = int(
        contract.get(
            "dimension",
            -1,
        )
    )

    expected_dtype = str(
        contract.get(
            "dtype",
            "",
        )
    )

    vector_shape = list(vectors.shape)

    shape_valid = vectors.shape == (
        expected_count,
        expected_dimension,
    )

    dtype_valid = str(vectors.dtype) == expected_dtype

    non_finite_value_count = 0
    below_norm_count = 0
    above_norm_count = 0

    minimum_norm = math.inf
    maximum_norm = 0.0
    norm_sum = 0.0
    scanned_vector_count = 0

    if vectors.ndim == 2:
        for start in range(
            0,
            vectors.shape[0],
            vector_scan_batch_size,
        ):
            end = min(
                start + vector_scan_batch_size,
                vectors.shape[0],
            )

            block = np.asarray(
                vectors[start:end],
                dtype=np.float32,
            )

            non_finite_value_count += int(np.size(block) - np.count_nonzero(np.isfinite(block)))

            norms = np.linalg.norm(
                block,
                axis=1,
            )

            below_norm_count += int(np.count_nonzero(norms < norm_min))

            above_norm_count += int(np.count_nonzero(norms > norm_max))

            if len(norms) > 0:
                minimum_norm = min(
                    minimum_norm,
                    float(norms.min()),
                )

                maximum_norm = max(
                    maximum_norm,
                    float(norms.max()),
                )

                norm_sum += float(norms.sum())

                scanned_vector_count += len(norms)

    else:
        # 形状异常时不按二维矩阵计算范数。
        # 最终通过 shape_valid 判定失败。
        non_finite_value_count = int(np.size(vectors) - np.count_nonzero(np.isfinite(vectors)))

    del vectors

    row_count = 0

    duplicate_chunk_ids = 0
    row_index_mismatches = 0
    chunk_id_mismatches = 0
    document_id_mismatches = 0
    content_hash_mismatches = 0
    retrieval_hash_mismatches = 0
    missing_side_records = 0

    seen_chunk_ids: set[str] = set()

    sentinel = object()

    source_iterator = iter_jsonl_objects(source_path)

    row_iterator = iter_jsonl_objects(rows_path)

    for index, pair in enumerate(
        zip_longest(
            source_iterator,
            row_iterator,
            fillvalue=sentinel,
        )
    ):
        source_row, mapping_row = pair

        if source_row is sentinel or mapping_row is sentinel:
            missing_side_records += 1
            continue

        source_record = cast(
            dict[str, Any],
            source_row,
        )

        mapping_record = cast(
            dict[str, Any],
            mapping_row,
        )

        row_count += 1

        if mapping_record.get("row_index") != index:
            row_index_mismatches += 1

        source_chunk_id = str(
            source_record.get(
                "chunk_id",
                "",
            )
        )

        mapping_chunk_id = str(
            mapping_record.get(
                "chunk_id",
                "",
            )
        )

        if mapping_chunk_id in seen_chunk_ids:
            duplicate_chunk_ids += 1
        else:
            seen_chunk_ids.add(mapping_chunk_id)

        if source_chunk_id != mapping_chunk_id:
            chunk_id_mismatches += 1

        source_document_id = str(
            source_record.get(
                "document_id",
                "",
            )
        )

        mapping_document_id = str(
            mapping_record.get(
                "document_id",
                "",
            )
        )

        if source_document_id != mapping_document_id:
            document_id_mismatches += 1

        source_content_hash = str(
            source_record.get(
                "content_hash",
                "",
            )
        )

        mapping_content_hash = str(
            mapping_record.get(
                "content_hash",
                "",
            )
        )

        if source_content_hash != mapping_content_hash:
            content_hash_mismatches += 1

        retrieval_text = str(
            source_record.get(
                "retrieval_text",
                "",
            )
        ).strip()

        expected_retrieval_hash = sha256_text(retrieval_text)

        actual_retrieval_hash = str(
            mapping_record.get(
                "retrieval_text_hash",
                "",
            )
        )

        if expected_retrieval_hash != actual_retrieval_hash:
            retrieval_hash_mismatches += 1

    artifact_files = manifest.get(
        "artifact_files",
        {},
    )

    if not isinstance(
        artifact_files,
        dict,
    ):
        artifact_files = {}

    vectors_manifest = artifact_files.get(
        "vectors",
        {},
    )

    rows_manifest = artifact_files.get(
        "rows",
        {},
    )

    if not isinstance(
        vectors_manifest,
        dict,
    ):
        vectors_manifest = {}

    if not isinstance(
        rows_manifest,
        dict,
    ):
        rows_manifest = {}

    vectors_sha256 = sha256_file(vectors_path)

    rows_sha256 = sha256_file(rows_path)

    source_sha256_valid = contract.get("source_sha256") == source_info.sha256

    source_count_valid = expected_count == source_info.record_count

    model_manifest_valid = contract.get("model_manifest_sha256") == model_manifest_sha256

    vectors_hash_valid = vectors_manifest.get("sha256") == vectors_sha256

    rows_hash_valid = rows_manifest.get("sha256") == rows_sha256

    vectors_manifest_shape_valid = vectors_manifest.get("shape") == vector_shape

    vectors_manifest_dtype_valid = vectors_manifest.get("dtype") == expected_dtype

    rows_manifest_count_valid = rows_manifest.get("record_count") == row_count

    average_norm = norm_sum / scanned_vector_count if scanned_vector_count else 0.0

    if math.isinf(minimum_norm):
        minimum_norm = 0.0

    passed = all(
        [
            manifest.get("status") == "complete",
            source_sha256_valid,
            source_count_valid,
            model_manifest_valid,
            vectors_hash_valid,
            rows_hash_valid,
            vectors_manifest_shape_valid,
            vectors_manifest_dtype_valid,
            rows_manifest_count_valid,
            shape_valid,
            dtype_valid,
            row_count == source_info.record_count,
            missing_side_records == 0,
            duplicate_chunk_ids == 0,
            row_index_mismatches == 0,
            chunk_id_mismatches == 0,
            document_id_mismatches == 0,
            content_hash_mismatches == 0,
            retrieval_hash_mismatches == 0,
            non_finite_value_count == 0,
            below_norm_count == 0,
            above_norm_count == 0,
        ]
    )

    return {
        "source_record_count": (source_info.record_count),
        "row_mapping_count": (row_count),
        "vector_shape": (vector_shape),
        "expected_dimension": (expected_dimension),
        "dtype": (expected_dtype),
        "source_sha256_valid": (source_sha256_valid),
        "source_count_valid": (source_count_valid),
        "model_manifest_valid": (model_manifest_valid),
        "vectors_hash_valid": (vectors_hash_valid),
        "rows_hash_valid": (rows_hash_valid),
        "vectors_manifest_shape_valid": (vectors_manifest_shape_valid),
        "vectors_manifest_dtype_valid": (vectors_manifest_dtype_valid),
        "rows_manifest_count_valid": (rows_manifest_count_valid),
        "shape_valid": (shape_valid),
        "dtype_valid": (dtype_valid),
        "missing_side_records": (missing_side_records),
        "duplicate_chunk_ids": (duplicate_chunk_ids),
        "row_index_mismatches": (row_index_mismatches),
        "chunk_id_mismatches": (chunk_id_mismatches),
        "document_id_mismatches": (document_id_mismatches),
        "content_hash_mismatches": (content_hash_mismatches),
        "retrieval_hash_mismatches": (retrieval_hash_mismatches),
        "non_finite_value_count": (non_finite_value_count),
        "below_norm_count": (below_norm_count),
        "above_norm_count": (above_norm_count),
        "minimum_norm": (minimum_norm),
        "maximum_norm": (maximum_norm),
        "average_norm": (average_norm),
        "passed": passed,
    }
