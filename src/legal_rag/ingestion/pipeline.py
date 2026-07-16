from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import ijson

from legal_rag.ingestion.normalizer import (
    normalize_record,
)


def _temporary_path(path: Path) -> Path:
    return path.with_name(f"{path.name}.tmp")


def _prepare_output_path(path: Path) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )


def normalize_dataset(
    source_path: Path,
    output_path: Path,
    rejected_path: Path,
    report_path: Path,
    progress_every: int = 1000,
) -> dict[str, Any]:
    """流式读取 JSON 数组并写出标准化 JSONL。"""

    if not source_path.exists():
        raise FileNotFoundError(f"原始数据集不存在：{source_path}")

    _prepare_output_path(output_path)
    _prepare_output_path(rejected_path)
    _prepare_output_path(report_path)

    output_temp = _temporary_path(output_path)
    rejected_temp = _temporary_path(rejected_path)

    output_temp.unlink(missing_ok=True)
    rejected_temp.unlink(missing_ok=True)

    processed_count = 0
    accepted_count = 0
    rejected_count = 0

    status_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    form_counts: Counter[str] = Counter()
    jurisdiction_counts: Counter[str] = Counter()
    quality_flag_counts: Counter[str] = Counter()

    toc_removed_count = 0
    revision_note_count = 0

    total_raw_char_count = 0
    total_clean_char_count = 0

    sample_documents: list[dict[str, Any]] = []

    try:
        with (
            source_path.open("rb") as source_file,
            output_temp.open(
                "w",
                encoding="utf-8",
            ) as output_file,
            rejected_temp.open(
                "w",
                encoding="utf-8",
            ) as rejected_file,
        ):
            records = ijson.items(
                source_file,
                "item",
            )

            for source_index, row in enumerate(records):
                processed_count += 1

                if not isinstance(row, Mapping):
                    invalid_record = {
                        "source_index": source_index,
                        "source_id": None,
                        "title": None,
                        "reasons": ["record_is_not_object"],
                    }

                    rejected_file.write(
                        json.dumps(
                            invalid_record,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                    rejected_count += 1
                    continue

                normalized_record, rejected_record = normalize_record(
                    source_index,
                    row,
                )

                if rejected_record is not None:
                    rejected_file.write(
                        json.dumps(
                            rejected_record,
                            ensure_ascii=False,
                        )
                        + "\n"
                    )

                    rejected_count += 1
                    continue

                if normalized_record is None:
                    raise RuntimeError("标准化函数返回了无效状态")

                normalized = normalized_record

                output_file.write(
                    json.dumps(
                        normalized,
                        ensure_ascii=False,
                    )
                    + "\n"
                )

                accepted_count += 1

                status_counts[str(normalized["status"])] += 1

                type_counts[str(normalized["document_type"])] += 1

                form_counts[str(normalized["document_form"])] += 1

                jurisdiction_counts[str(normalized["jurisdiction_level"])] += 1

                quality_flags = normalized["quality_flags"]

                if isinstance(
                    quality_flags,
                    list,
                ):
                    quality_flag_counts.update(str(flag) for flag in quality_flags)

                normalization_info = normalized["normalization"]

                if isinstance(
                    normalization_info,
                    Mapping,
                ):
                    if bool(normalization_info.get("toc_removed")):
                        toc_removed_count += 1

                if normalized["revision_note"]:
                    revision_note_count += 1

                total_raw_char_count += len(
                    str(
                        row.get(
                            "content",
                            "",
                        )
                    )
                )

                total_clean_char_count += int(normalized["content_char_count"])

                if len(sample_documents) < 10:
                    sample_documents.append(
                        {
                            "document_id": (normalized["document_id"]),
                            "source_id": (normalized["source_id"]),
                            "title": (normalized["title"]),
                            "document_type": (normalized["document_type"]),
                            "document_form": (normalized["document_form"]),
                            "status": (normalized["status"]),
                            "publication_date": (normalized["publication_date"]),
                            "effective_date_candidate": (normalized["effective_date_candidate"]),
                            "content_char_count": (normalized["content_char_count"]),
                            "quality_flags": (normalized["quality_flags"]),
                        }
                    )

                if progress_every > 0 and processed_count % progress_every == 0:
                    print(
                        "已处理："
                        f"{processed_count}，"
                        "成功："
                        f"{accepted_count}，"
                        "拒绝："
                        f"{rejected_count}",
                        flush=True,
                    )

        os.replace(
            output_temp,
            output_path,
        )
        os.replace(
            rejected_temp,
            rejected_path,
        )

    except Exception:
        output_temp.unlink(missing_ok=True)
        rejected_temp.unlink(missing_ok=True)
        raise

    report: dict[str, Any] = {
        "source_path": str(source_path.resolve()),
        "output_path": str(output_path.resolve()),
        "rejected_path": str(rejected_path.resolve()),
        "processed_count": processed_count,
        "accepted_count": accepted_count,
        "rejected_count": rejected_count,
        "status_counts": dict(status_counts.most_common()),
        "document_type_counts": dict(type_counts.most_common()),
        "document_form_counts": dict(form_counts.most_common()),
        "jurisdiction_counts": dict(jurisdiction_counts.most_common()),
        "quality_flag_counts": dict(quality_flag_counts.most_common()),
        "toc_removed_count": (toc_removed_count),
        "revision_note_count": (revision_note_count),
        "total_raw_char_count": (total_raw_char_count),
        "total_clean_char_count": (total_clean_char_count),
        "sample_documents": (sample_documents),
        "passed": (processed_count > 0 and accepted_count + rejected_count == processed_count),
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
