from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from legal_rag.ingestion.classifier import (
    CORE_DOCUMENT_TYPES,
    PRIMARY_DOCUMENT_FORMS,
)
from legal_rag.ingestion.enrichment_pipeline import (
    PARTITION_NAMES,
)


def iter_jsonl(
    path: Path,
) -> Iterator[dict[str, Any]]:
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
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"{path} 第 {line_number} 行无效") from exc

            if not isinstance(row, dict):
                raise TypeError(f"{path} 第 {line_number} 行不是对象")

            yield row


def validate_partition_row(
    partition: str,
    row: dict[str, Any],
) -> list[str]:
    errors: list[str] = []

    status = str(row.get("status"))
    jurisdiction_level = str(row.get("jurisdiction_level"))
    document_type = str(row.get("document_type"))
    document_form = str(row.get("document_form"))
    is_latest = bool(row.get("is_latest_effective_in_group"))

    if partition == "current_core":
        if status != "effective":
            errors.append("current_core_status")

        if jurisdiction_level != "national":
            errors.append("current_core_jurisdiction")

        if document_type not in (CORE_DOCUMENT_TYPES):
            errors.append("current_core_type")

        if document_form not in (PRIMARY_DOCUMENT_FORMS):
            errors.append("current_core_form")

        if not is_latest:
            errors.append("current_core_not_latest")

    elif partition == "local_current":
        if status != "effective":
            errors.append("local_current_status")

        if jurisdiction_level != "local":
            errors.append("local_current_jurisdiction")

    elif partition == "history":
        is_valid_history = status in {
            "amended",
            "repealed",
        } or (status == "effective" and document_form in PRIMARY_DOCUMENT_FORMS and not is_latest)

        if not is_valid_history:
            errors.append("history_rule")

    elif partition == "quarantine":
        if status not in {
            "unknown",
            "not_yet_effective",
        }:
            errors.append("quarantine_status")

    elif partition == "current_supplemental":
        if status != "effective":
            errors.append("supplemental_status")

        if jurisdiction_level != "national":
            errors.append("supplemental_jurisdiction")

    return errors


def validate_partitions(
    *,
    enriched_path: Path,
    partition_dir: Path,
    expected_records: int,
) -> dict[str, Any]:
    enriched_ids: set[str] = set()

    for row in iter_jsonl(enriched_path):
        enriched_ids.add(str(row["document_id"]))

    partition_ids: set[str] = set()
    duplicate_partition_ids = 0
    invalid_partition_rows = 0

    partition_counts: Counter[str] = Counter()
    error_counts: Counter[str] = Counter()
    issue_samples: list[dict[str, Any]] = []

    for partition in PARTITION_NAMES:
        path = partition_dir / f"{partition}.jsonl"

        if not path.exists():
            raise FileNotFoundError(f"缺少分区文件：{path}")

        for row in iter_jsonl(path):
            partition_counts[partition] += 1

            document_id = str(row["document_id"])

            if document_id in partition_ids:
                duplicate_partition_ids += 1
            else:
                partition_ids.add(document_id)

            declared_partition = str(
                row.get(
                    "dataset_partition",
                    "",
                )
            )

            if declared_partition != partition:
                invalid_partition_rows += 1
                error_counts["declared_partition_mismatch"] += 1

            errors = validate_partition_row(
                partition,
                row,
            )

            if errors:
                invalid_partition_rows += 1
                error_counts.update(errors)

                if len(issue_samples) < 30:
                    issue_samples.append(
                        {
                            "document_id": (document_id),
                            "title": row.get("title"),
                            "partition": (partition),
                            "errors": errors,
                        }
                    )

    missing_from_partitions = enriched_ids - partition_ids

    unexpected_partition_ids = partition_ids - enriched_ids

    passed = not any(
        [
            len(enriched_ids) != expected_records,
            len(partition_ids) != expected_records,
            duplicate_partition_ids > 0,
            invalid_partition_rows > 0,
            bool(missing_from_partitions),
            bool(unexpected_partition_ids),
        ]
    )

    return {
        "enriched_record_count": len(enriched_ids),
        "partition_record_count": len(partition_ids),
        "expected_records": (expected_records),
        "partition_counts": dict(partition_counts),
        "duplicate_partition_ids": (duplicate_partition_ids),
        "invalid_partition_rows": (invalid_partition_rows),
        "missing_from_partitions": len(missing_from_partitions),
        "unexpected_partition_ids": len(unexpected_partition_ids),
        "error_counts": dict(error_counts.most_common()),
        "issue_samples": issue_samples,
        "passed": passed,
    }
