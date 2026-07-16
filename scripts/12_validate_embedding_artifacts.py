from __future__ import annotations

import argparse
import json
from pathlib import Path

from legal_rag.embeddings.artifact_validator import (
    validate_embedding_artifacts,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=("验证离线 Embedding 向量产物"))

    parser.add_argument(
        "--chunks",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--artifact-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--model-manifest",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True,
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    report = validate_embedding_artifacts(
        source_path=args.chunks,
        artifact_dir=(args.artifact_dir),
        model_manifest_path=(args.model_manifest),
    )

    report_path = args.report.expanduser().resolve()

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== Embedding 产物验证 =====")

    keys = [
        "source_record_count",
        "row_mapping_count",
        "vector_shape",
        "expected_dimension",
        "dtype",
        "source_sha256_valid",
        "model_manifest_valid",
        "vectors_hash_valid",
        "rows_hash_valid",
        "shape_valid",
        "dtype_valid",
        "missing_side_records",
        "duplicate_chunk_ids",
        "row_index_mismatches",
        "chunk_id_mismatches",
        "content_hash_mismatches",
        "retrieval_hash_mismatches",
        "non_finite_value_count",
        "below_norm_count",
        "above_norm_count",
        "minimum_norm",
        "maximum_norm",
        "average_norm",
        "passed",
    ]

    for key in keys:
        print(f"{key}: {report[key]}")

    print(f"\n报告文件：{report_path}")

    if not report["passed"]:
        raise SystemExit("\nFAIL：Embedding 产物验证失败。")

    print("\nPASS：Embedding 产物完整性验证通过。")


if __name__ == "__main__":
    main()
