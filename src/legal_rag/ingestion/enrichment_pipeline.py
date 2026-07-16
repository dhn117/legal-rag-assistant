from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any, TextIO

from legal_rag.ingestion.classifier import (
    PRIMARY_DOCUMENT_FORMS,
    build_version_group_id,
    canonicalize_title,
    classify_partition,
    detect_region_info,
    extract_target_law_title,
)

PARTITION_NAMES = (
    "current_core",
    "current_supplemental",
    "local_current",
    "history",
    "quarantine",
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
                raise RuntimeError(f"JSONL 第 {line_number} 行解析失败") from exc

            if not isinstance(row, dict):
                raise TypeError(f"JSONL 第 {line_number} 行不是对象")

            yield row


def as_int(
    value: object,
    default: int = 0,
) -> int:
    if isinstance(value, int):
        return value

    try:
        return int(str(value))
    except (TypeError, ValueError):
        return default


def enrich_metadata(
    row: dict[str, Any],
) -> dict[str, Any]:
    title = str(row.get("title", "")).strip()
    authority = str(row.get("authority", "")).strip()
    document_type = str(row.get("document_type", "")).strip()
    jurisdiction_level = str(
        row.get(
            "jurisdiction_level",
            "national",
        )
    ).strip()

    canonical_title = canonicalize_title(title)

    target_law_title = extract_target_law_title(title)

    region_info = detect_region_info(
        jurisdiction_level=jurisdiction_level,
        authority=authority,
        title=title,
    )

    version_group_id = build_version_group_id(
        canonical_title=canonical_title,
        document_type=document_type,
        jurisdiction_level=jurisdiction_level,
        region_name=region_info.region_name,
    )

    return {
        "canonical_title": canonical_title,
        "target_law_title": target_law_title,
        "region_name": (region_info.region_name),
        "province_name": (region_info.province_name),
        "region_level": (region_info.region_level),
        "version_group_id": (version_group_id),
    }


def version_sort_key(
    row: dict[str, Any],
) -> tuple[str, str, int, int]:
    publication_date = str(
        row.get(
            "publication_date",
            "",
        )
        or ""
    )

    effective_date = str(
        row.get(
            "effective_date_candidate",
            "",
        )
        or ""
    )

    content_char_count = as_int(
        row.get("content_char_count"),
    )

    source_index = as_int(
        row.get("source_index"),
    )

    # 日期越新、正文越完整越优先。
    # 日期和长度相同时优先数据集中较早出现的记录。
    return (
        publication_date,
        effective_date,
        content_char_count,
        -source_index,
    )


def is_latest_candidate(
    row: dict[str, Any],
) -> bool:
    return (
        str(row.get("status")) == "effective"
        and str(row.get("document_form")) in PRIMARY_DOCUMENT_FORMS
    )


def temporary_path(
    path: Path,
) -> Path:
    return path.with_name(f"{path.name}.tmp")


def write_jsonl_row(
    file: TextIO,
    row: dict[str, Any],
) -> None:
    file.write(
        json.dumps(
            row,
            ensure_ascii=False,
        )
        + "\n"
    )


def enrich_and_partition(
    *,
    input_path: Path,
    enriched_output_path: Path,
    partition_dir: Path,
    report_path: Path,
    progress_every: int = 1000,
) -> dict[str, Any]:
    """两遍扫描完成版本分组和数据分区。"""

    if not input_path.exists():
        raise FileNotFoundError(f"标准化数据不存在：{input_path}")

    enriched_output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    partition_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    group_counts: Counter[str] = Counter()

    latest_candidates: dict[
        str,
        tuple[
            tuple[str, str, int, int],
            str,
        ],
    ] = {}

    first_pass_count = 0

    print(
        "第一遍扫描：构建版本分组……",
        flush=True,
    )

    for row in iter_jsonl(input_path):
        first_pass_count += 1

        metadata = enrich_metadata(row)

        version_group_id = str(metadata["version_group_id"])

        group_counts[version_group_id] += 1

        if is_latest_candidate(row):
            document_id = str(row["document_id"])

            candidate = (
                version_sort_key(row),
                document_id,
            )

            previous = latest_candidates.get(version_group_id)

            if previous is None or candidate[0] > previous[0]:
                latest_candidates[version_group_id] = candidate

        if progress_every > 0 and first_pass_count % progress_every == 0:
            print(
                f"第一遍已处理：{first_pass_count}",
                flush=True,
            )

    latest_document_ids = {
        group_id: candidate[1] for group_id, candidate in latest_candidates.items()
    }

    enriched_temp = temporary_path(enriched_output_path)

    partition_paths = {name: (partition_dir / f"{name}.jsonl") for name in PARTITION_NAMES}

    partition_temp_paths = {name: temporary_path(path) for name, path in partition_paths.items()}

    enriched_temp.unlink(missing_ok=True)

    for temp_path in partition_temp_paths.values():
        temp_path.unlink(missing_ok=True)

    partition_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    region_level_counts: Counter[str] = Counter()
    document_form_counts: Counter[str] = Counter()

    second_pass_count = 0

    print(
        "第二遍扫描：写入增强数据和分区……",
        flush=True,
    )

    try:
        with ExitStack() as stack:
            enriched_file = stack.enter_context(
                enriched_temp.open(
                    "w",
                    encoding="utf-8",
                )
            )

            partition_files: dict[
                str,
                TextIO,
            ] = {}

            for name, temp_path in partition_temp_paths.items():
                partition_files[name] = stack.enter_context(
                    temp_path.open(
                        "w",
                        encoding="utf-8",
                    )
                )

            for row in iter_jsonl(input_path):
                second_pass_count += 1

                metadata = enrich_metadata(row)

                version_group_id = str(metadata["version_group_id"])

                document_id = str(row["document_id"])

                document_form = str(row["document_form"])
                status = str(row["status"])
                jurisdiction_level = str(row["jurisdiction_level"])
                document_type = str(row["document_type"])

                is_latest = latest_document_ids.get(version_group_id) == document_id

                partition = classify_partition(
                    status=status,
                    jurisdiction_level=(jurisdiction_level),
                    document_type=(document_type),
                    document_form=(document_form),
                    is_latest_effective_in_group=(is_latest),
                )

                enriched_row = {
                    **row,
                    **metadata,
                    "version_count": (group_counts[version_group_id]),
                    "is_latest_effective_in_group": (is_latest),
                    "dataset_partition": (partition),
                }

                write_jsonl_row(
                    enriched_file,
                    enriched_row,
                )

                write_jsonl_row(
                    partition_files[partition],
                    enriched_row,
                )

                partition_counts[partition] += 1
                status_counts[status] += 1

                region_level_counts[str(metadata["region_level"])] += 1

                document_form_counts[document_form] += 1

                if progress_every > 0 and second_pass_count % progress_every == 0:
                    print(
                        f"第二遍已处理：{second_pass_count}",
                        flush=True,
                    )

        os.replace(
            enriched_temp,
            enriched_output_path,
        )

        for name, temp_path in partition_temp_paths.items():
            os.replace(
                temp_path,
                partition_paths[name],
            )

    except Exception:
        enriched_temp.unlink(missing_ok=True)

        for temp_path in partition_temp_paths.values():
            temp_path.unlink(missing_ok=True)

        raise

    report: dict[str, Any] = {
        "input_path": str(input_path.resolve()),
        "enriched_output_path": str(enriched_output_path.resolve()),
        "partition_dir": str(partition_dir.resolve()),
        "first_pass_count": (first_pass_count),
        "second_pass_count": (second_pass_count),
        "version_group_count": len(group_counts),
        "multi_version_group_count": sum(1 for count in group_counts.values() if count > 1),
        "latest_candidate_group_count": len(latest_candidates),
        "partition_counts": dict(partition_counts),
        "status_counts": dict(status_counts.most_common()),
        "region_level_counts": dict(region_level_counts.most_common()),
        "document_form_counts": dict(document_form_counts.most_common()),
        "partition_paths": {name: str(path.resolve()) for name, path in partition_paths.items()},
        "passed": (
            first_pass_count > 0
            and first_pass_count == second_pass_count
            and sum(partition_counts.values()) == first_pass_count
        ),
    }

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return report
