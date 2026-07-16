from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from legal_rag.core.config import (
    PROJECT_ROOT,
)
from legal_rag.search.bulk_indexer import (
    PartitionIndexingInput,
    iter_partition_documents,
    send_bulk_batch,
)
from legal_rag.search.client import (
    build_elasticsearch_client,
)
from legal_rag.search.config import (
    ElasticsearchSettings,
)
from legal_rag.search.index_admin import (
    load_legal_index_contract,
    response_body,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("将法律 Chunk 文本、元数据和向量批量写入 Elasticsearch")
    )

    parser.add_argument(
        "--contract",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "elasticsearch_index_contract.json"),
    )

    parser.add_argument(
        "--creation-report",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "elasticsearch_index_creation_report.json"),
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "elasticsearch_bulk_index_checkpoint.json"),
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "elasticsearch_bulk_index_report.json"),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--max-documents",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    parser.add_argument(
        "--reset-checkpoint",
        action="store_true",
    )

    return parser.parse_args()


def load_json_object(
    path: Path,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)

    payload = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(payload, dict):
        raise TypeError(f"{path} 不是 JSON 对象")

    return payload


def build_partitions() -> list[PartitionIndexingInput]:
    return [
        PartitionIndexingInput(
            partition_name="current_core",
            chunks_path=(PROJECT_ROOT / "data" / "processed" / "current_core_chunks.jsonl"),
            rows_path=(PROJECT_ROOT / "data" / "embeddings" / "current_core" / "rows.jsonl"),
            vectors_path=(PROJECT_ROOT / "data" / "embeddings" / "current_core" / "vectors.npy"),
            expected_count=53053,
        ),
        PartitionIndexingInput(
            partition_name="current_supplemental",
            chunks_path=(PROJECT_ROOT / "data" / "processed" / "current_supplemental_chunks.jsonl"),
            rows_path=(
                PROJECT_ROOT / "data" / "embeddings" / "current_supplemental" / "rows.jsonl"
            ),
            vectors_path=(
                PROJECT_ROOT / "data" / "embeddings" / "current_supplemental" / "vectors.npy"
            ),
            expected_count=521,
        ),
    ]


def initial_checkpoint(
    partitions: list[PartitionIndexingInput],
    *,
    index_name: str,
    index_definition_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "index_name": index_name,
        "index_definition_sha256": index_definition_sha256,
        "partition_progress": {
            partition.partition_name: {
                "next_row": 0,
                "expected_count": partition.expected_count,
            }
            for partition in partitions
        },
        "completed": False,
        "updated_at_utc": datetime.now(UTC).isoformat(),
    }


def load_or_create_checkpoint(
    path: Path,
    *,
    partitions: list[PartitionIndexingInput],
    index_name: str,
    index_definition_sha256: str,
    reset: bool,
) -> dict[str, Any]:
    if reset and path.exists():
        path.unlink()

    if not path.exists():
        return initial_checkpoint(
            partitions,
            index_name=index_name,
            index_definition_sha256=index_definition_sha256,
        )

    checkpoint = load_json_object(path)

    if checkpoint.get("index_name") != index_name:
        raise RuntimeError("checkpoint 中的 index_name 与当前写入目标不一致")

    if checkpoint.get("index_definition_sha256") != index_definition_sha256:
        raise RuntimeError("checkpoint 中的索引定义哈希与当前契约不一致")

    return checkpoint


def save_checkpoint(
    path: Path,
    checkpoint: dict[str, Any],
) -> None:
    checkpoint["updated_at_utc"] = datetime.now(UTC).isoformat()

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    temporary_path.write_text(
        json.dumps(
            checkpoint,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)


def assert_creation_report_ready(
    path: Path,
) -> None:
    report = load_json_object(path)

    if report.get("passed") is not True:
        raise RuntimeError("索引创建报告未通过验收")

    if report.get("created_now") is True and report.get("current_document_count") != 0:
        raise RuntimeError("索引创建报告显示初始文档数不是 0")


def main() -> None:
    args = parse_args()

    if args.batch_size <= 0:
        raise SystemExit("FAIL：batch-size 必须大于 0")

    if args.progress_every <= 0:
        raise SystemExit("FAIL：progress-every 必须大于 0")

    if args.max_documents is not None and args.max_documents <= 0:
        raise SystemExit("FAIL：max-documents 必须大于 0")

    settings = ElasticsearchSettings()

    contract = load_legal_index_contract(args.contract.resolve())

    assert_creation_report_ready(args.creation_report.resolve())

    partitions = build_partitions()

    checkpoint = load_or_create_checkpoint(
        args.checkpoint.resolve(),
        partitions=partitions,
        index_name=settings.write_alias,
        index_definition_sha256=contract.definition_sha256,
        reset=(args.reset_checkpoint and not args.dry_run),
    )

    indexed_at_utc = datetime.now(UTC).isoformat()

    partition_progress = checkpoint["partition_progress"]

    total_seen = 0
    total_sent = 0
    partition_results: dict[str, Any] = {}

    print("\n===== Elasticsearch Bulk 索引任务 =====")
    print("dry_run:", args.dry_run)
    print(
        "partial_run:",
        args.max_documents is not None,
    )
    print(
        "write_alias:",
        settings.write_alias,
    )
    print(
        "embedding_dimension:",
        contract.embedding_dimension,
    )
    print(
        "expected_document_count:",
        contract.expected_document_count,
    )
    print("batch_size:", args.batch_size)

    client = None

    if not args.dry_run:
        client = build_elasticsearch_client(settings)

    try:
        if client is not None:
            if client.ping() is not True:
                raise RuntimeError("无法连接 Elasticsearch")

        for partition in partitions:
            progress_payload = partition_progress[partition.partition_name]

            start_row = int(progress_payload["next_row"])

            remaining_limit = None

            if args.max_documents is not None:
                remaining_limit = max(
                    args.max_documents - total_seen,
                    0,
                )

            if remaining_limit == 0:
                break

            print(
                "\n开始分区：",
                partition.partition_name,
                "，start_row=",
                start_row,
                sep="",
            )

            current_batch: list[dict[str, Any]] = []

            partition_seen = 0
            partition_sent = 0
            current_row = start_row

            for document in iter_partition_documents(
                partition=partition,
                expected_dimension=(contract.embedding_dimension),
                indexed_at_utc=indexed_at_utc,
                start_row=start_row,
                max_documents=remaining_limit,
            ):
                current_batch.append(document)
                partition_seen += 1
                total_seen += 1
                current_row += 1

                should_flush = len(current_batch) >= args.batch_size

                if not should_flush:
                    continue

                if not args.dry_run:
                    assert client is not None

                    success_count = send_bulk_batch(
                        client=client,
                        index_name=settings.write_alias,
                        documents=current_batch,
                        request_timeout_seconds=(settings.request_timeout_seconds),
                        max_retries=settings.max_retries,
                    )

                    partition_sent += success_count
                    total_sent += success_count

                    progress_payload["next_row"] = current_row

                    save_checkpoint(
                        args.checkpoint.resolve(),
                        checkpoint,
                    )

                else:
                    partition_sent += len(current_batch)
                    total_sent += len(current_batch)

                if total_seen % args.progress_every == 0:
                    print(
                        "progress:",
                        total_seen,
                    )

                current_batch.clear()

            if current_batch:
                if not args.dry_run:
                    assert client is not None

                    success_count = send_bulk_batch(
                        client=client,
                        index_name=settings.write_alias,
                        documents=current_batch,
                        request_timeout_seconds=(settings.request_timeout_seconds),
                        max_retries=settings.max_retries,
                    )

                    partition_sent += success_count
                    total_sent += success_count

                    progress_payload["next_row"] = current_row

                    save_checkpoint(
                        args.checkpoint.resolve(),
                        checkpoint,
                    )

                else:
                    partition_sent += len(current_batch)
                    total_sent += len(current_batch)

                current_batch.clear()

            partition_results[partition.partition_name] = {
                "start_row": start_row,
                "end_row": current_row,
                "seen": partition_seen,
                "sent_or_validated": partition_sent,
                "expected_count": partition.expected_count,
            }

        if not args.dry_run:
            assert client is not None

            client.indices.refresh(index=settings.write_alias)

            count_response = response_body(client.count(index=settings.read_alias))

            current_count = int(
                count_response.get(
                    "count",
                    -1,
                )
            )

        else:
            current_count = -1

    finally:
        if client is not None:
            client.close()

    partial_run = args.max_documents is not None

    if not args.dry_run:
        checkpoint["completed"] = (
            not partial_run and current_count == contract.expected_document_count
        )

        save_checkpoint(
            args.checkpoint.resolve(),
            checkpoint,
        )

    passed = total_sent == total_seen and total_seen > 0

    if not args.dry_run:
        if partial_run:
            passed = passed and current_count >= total_sent
        else:
            passed = passed and current_count == contract.expected_document_count

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "dry_run": args.dry_run,
        "partial_run": partial_run,
        "write_alias": settings.write_alias,
        "read_alias": settings.read_alias,
        "embedding_dimension": contract.embedding_dimension,
        "expected_document_count": contract.expected_document_count,
        "total_seen": total_seen,
        "total_sent_or_validated": total_sent,
        "current_document_count": current_count,
        "partition_results": partition_results,
        "passed": passed,
    }

    args.report.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.report.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== Bulk 索引结果 =====")

    for key, value in report.items():
        print(f"{key}: {value}")

    print(
        "\n报告文件：",
        args.report.resolve(),
        sep="",
    )

    if not passed:
        raise SystemExit("\nFAIL：Bulk 索引任务未通过验收。")

    if args.dry_run:
        print("\nPASS：Bulk 文档装配 dry-run 通过；未写入集群。")

    elif partial_run:
        print("\nPASS：Bulk 部分真实写入 Canary 通过。")

    else:
        print("\nPASS：法律 Chunk、元数据和向量已写入 Elasticsearch。")


if __name__ == "__main__":
    main()
