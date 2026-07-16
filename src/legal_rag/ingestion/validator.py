from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

ALLOWED_STATUSES = {
    "effective",
    "amended",
    "repealed",
    "not_yet_effective",
    "unknown",
}

REQUIRED_FIELDS = {
    "schema_version",
    "document_id",
    "source_index",
    "source_id",
    "title",
    "document_type",
    "document_form",
    "status",
    "content",
    "content_hash",
    "content_char_count",
    "source_url",
}


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def validate_normalized_dataset(
    path: Path,
    expected_records: int | None = None,
) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"标准化文件不存在：{path}")

    record_count = 0
    invalid_json_lines = 0
    invalid_object_lines = 0
    missing_field_records = 0
    empty_content_records = 0
    duplicate_document_ids = 0
    invalid_status_records = 0
    content_hash_mismatches = 0
    content_length_mismatches = 0

    seen_document_ids: set[str] = set()
    status_counts: Counter[str] = Counter()
    form_counts: Counter[str] = Counter()

    issue_samples: list[dict[str, Any]] = []
    document_samples: list[dict[str, Any]] = []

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

            record_count += 1

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                invalid_json_lines += 1

                if len(issue_samples) < 30:
                    issue_samples.append(
                        {
                            "line_number": (line_number),
                            "issue": ("invalid_json"),
                            "message": str(exc),
                        }
                    )

                continue

            if not isinstance(row, dict):
                invalid_object_lines += 1
                continue

            missing_fields = sorted(REQUIRED_FIELDS.difference(row.keys()))

            if missing_fields:
                missing_field_records += 1

                if len(issue_samples) < 30:
                    issue_samples.append(
                        {
                            "line_number": (line_number),
                            "issue": ("missing_fields"),
                            "fields": (missing_fields),
                        }
                    )

            document_id = str(
                row.get(
                    "document_id",
                    "",
                )
            ).strip()

            if document_id in seen_document_ids:
                duplicate_document_ids += 1
            elif document_id:
                seen_document_ids.add(document_id)

            content = str(
                row.get(
                    "content",
                    "",
                )
            )

            if not content.strip():
                empty_content_records += 1

            expected_hash = str(
                row.get(
                    "content_hash",
                    "",
                )
            )

            if content and expected_hash and _sha256(content) != expected_hash:
                content_hash_mismatches += 1

            expected_length = row.get("content_char_count")

            if isinstance(
                expected_length,
                int,
            ) and expected_length != len(content):
                content_length_mismatches += 1

            status = str(
                row.get(
                    "status",
                    "",
                )
            )

            status_counts[status] += 1

            if status not in ALLOWED_STATUSES:
                invalid_status_records += 1

            document_form = str(
                row.get(
                    "document_form",
                    "",
                )
            )

            form_counts[document_form] += 1

            if len(document_samples) < 20:
                document_samples.append(
                    {
                        "document_id": (document_id),
                        "title": row.get("title"),
                        "document_type": (row.get("document_type")),
                        "document_form": (document_form),
                        "status": status,
                        "publication_date": (row.get("publication_date")),
                        "effective_date_candidate": (row.get("effective_date_candidate")),
                        "content_char_count": (len(content)),
                        "quality_flags": (row.get("quality_flags")),
                    }
                )

    expected_count_mismatch = expected_records is not None and record_count != expected_records

    passed = not any(
        [
            record_count == 0,
            invalid_json_lines > 0,
            invalid_object_lines > 0,
            missing_field_records > 0,
            empty_content_records > 0,
            duplicate_document_ids > 0,
            invalid_status_records > 0,
            content_hash_mismatches > 0,
            content_length_mismatches > 0,
            expected_count_mismatch,
        ]
    )

    return {
        "source_path": str(path.resolve()),
        "record_count": record_count,
        "expected_records": (expected_records),
        "expected_count_mismatch": (expected_count_mismatch),
        "invalid_json_lines": (invalid_json_lines),
        "invalid_object_lines": (invalid_object_lines),
        "missing_field_records": (missing_field_records),
        "empty_content_records": (empty_content_records),
        "duplicate_document_ids": (duplicate_document_ids),
        "invalid_status_records": (invalid_status_records),
        "content_hash_mismatches": (content_hash_mismatches),
        "content_length_mismatches": (content_length_mismatches),
        "status_counts": dict(status_counts.most_common()),
        "document_form_counts": dict(form_counts.most_common()),
        "issue_samples": issue_samples,
        "document_samples": (document_samples),
        "passed": passed,
    }
