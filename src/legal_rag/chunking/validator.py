from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

CN_NUMBER = "零〇一二三四五六七八九十百千万两"

TRAILING_ORDINAL_HEADING_PATTERN = re.compile(
    rf"(?:^|\n)"
    rf"[{CN_NUMBER}]+、"
    rf"[^\n。！？；：]{{1,30}}$"
)

ARTICLE_SEGMENT_TYPES = {
    "article",
    "amendment_article",
}

REQUIRED_FIELDS = {
    "chunk_id",
    "document_id",
    "title",
    "document_type",
    "document_form",
    "status",
    "dataset_partition",
    "parser_route",
    "segment_type",
    "segment_index",
    "part_index",
    "content",
    "content_char_count",
    "content_hash",
    "retrieval_text",
    "source_url",
}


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
                raise RuntimeError(f"{path} 第 {line_number} 行不是有效 JSON") from exc

            if not isinstance(row, dict):
                raise TypeError(f"{path} 第 {line_number} 行不是 JSON 对象")

            yield row


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def validate_chunks(
    *,
    document_path: Path,
    chunk_path: Path,
    max_chars: int,
    expected_documents: int | None = None,
    expected_partition: str | None = None,
) -> dict[str, Any]:
    document_ids: set[str] = set()

    for document in iter_jsonl(document_path):
        document_ids.add(str(document["document_id"]))

    chunk_ids: set[str] = set()
    chunk_document_ids: set[str] = set()

    chunk_count = 0
    invalid_json_objects = 0
    missing_field_records = 0
    empty_content_records = 0
    duplicate_chunk_ids = 0
    oversized_chunks = 0
    article_chunks_without_number = 0
    content_hash_mismatches = 0
    content_length_mismatches = 0
    partition_mismatches = 0
    empty_retrieval_text_records = 0
    trailing_ordinal_heading_chunks = 0

    segment_type_counts: Counter[str] = Counter()
    parser_route_counts: Counter[str] = Counter()

    issue_samples: list[dict[str, Any]] = []

    for chunk in iter_jsonl(chunk_path):
        chunk_count += 1

        if not isinstance(chunk, dict):
            invalid_json_objects += 1
            continue

        missing_fields = sorted(REQUIRED_FIELDS.difference(chunk.keys()))

        if missing_fields:
            missing_field_records += 1

            if len(issue_samples) < 30:
                issue_samples.append(
                    {
                        "chunk_id": (chunk.get("chunk_id")),
                        "issue": ("missing_fields"),
                        "fields": (missing_fields),
                    }
                )

        chunk_id = str(
            chunk.get(
                "chunk_id",
                "",
            )
        )

        if chunk_id in chunk_ids:
            duplicate_chunk_ids += 1
        elif chunk_id:
            chunk_ids.add(chunk_id)

        document_id = str(
            chunk.get(
                "document_id",
                "",
            )
        )

        if document_id:
            chunk_document_ids.add(document_id)

        content = str(
            chunk.get(
                "content",
                "",
            )
        )

        if not content.strip():
            empty_content_records += 1

        if len(content) > max_chars:
            oversized_chunks += 1

        expected_length = chunk.get("content_char_count")

        if isinstance(
            expected_length,
            int,
        ) and expected_length != len(content):
            content_length_mismatches += 1

        expected_hash = str(
            chunk.get(
                "content_hash",
                "",
            )
        )

        if expected_hash and sha256_text(content) != expected_hash:
            content_hash_mismatches += 1

        segment_type = str(
            chunk.get(
                "segment_type",
                "",
            )
        )
        if (
            segment_type == "article"
            and TRAILING_ORDINAL_HEADING_PATTERN.search(content.strip()) is not None
        ):
            trailing_ordinal_heading_chunks += 1

            if len(issue_samples) < 30:
                issue_samples.append(
                    {
                        "chunk_id": chunk.get("chunk_id"),
                        "document_id": chunk.get("document_id"),
                        "title": chunk.get("title"),
                        "article_number": chunk.get("article_number"),
                        "issue": ("trailing_ordinal_heading"),
                        "content_tail": (content[-200:]),
                    }
                )

        segment_type_counts[segment_type] += 1

        parser_route = str(
            chunk.get(
                "parser_route",
                "",
            )
        )

        parser_route_counts[parser_route] += 1

        if (
            segment_type in ARTICLE_SEGMENT_TYPES
            and not str(
                chunk.get(
                    "article_number",
                    "",
                )
                or ""
            ).strip()
        ):
            article_chunks_without_number += 1

        retrieval_text = str(
            chunk.get(
                "retrieval_text",
                "",
            )
        )

        if not retrieval_text.strip():
            empty_retrieval_text_records += 1

        if (
            expected_partition is not None
            and str(
                chunk.get(
                    "dataset_partition",
                    "",
                )
            )
            != expected_partition
        ):
            partition_mismatches += 1

    missing_document_ids = document_ids - chunk_document_ids

    unexpected_document_ids = chunk_document_ids - document_ids

    expected_document_mismatch = (
        expected_documents is not None and len(document_ids) != expected_documents
    )

    passed = not any(
        [
            len(document_ids) == 0,
            chunk_count == 0,
            invalid_json_objects > 0,
            missing_field_records > 0,
            empty_content_records > 0,
            duplicate_chunk_ids > 0,
            oversized_chunks > 0,
            article_chunks_without_number > 0,
            content_hash_mismatches > 0,
            content_length_mismatches > 0,
            partition_mismatches > 0,
            empty_retrieval_text_records > 0,
            trailing_ordinal_heading_chunks > 0,
            bool(missing_document_ids),
            bool(unexpected_document_ids),
            expected_document_mismatch,
        ]
    )

    return {
        "document_count": len(document_ids),
        "chunk_count": chunk_count,
        "expected_documents": (expected_documents),
        "expected_document_mismatch": (expected_document_mismatch),
        "invalid_json_objects": (invalid_json_objects),
        "missing_field_records": (missing_field_records),
        "empty_content_records": (empty_content_records),
        "duplicate_chunk_ids": (duplicate_chunk_ids),
        "oversized_chunks": (oversized_chunks),
        "article_chunks_without_number": (article_chunks_without_number),
        "content_hash_mismatches": (content_hash_mismatches),
        "content_length_mismatches": (content_length_mismatches),
        "partition_mismatches": (partition_mismatches),
        "empty_retrieval_text_records": (empty_retrieval_text_records),
        "trailing_ordinal_heading_chunks": (trailing_ordinal_heading_chunks),
        "missing_document_ids": len(missing_document_ids),
        "unexpected_document_ids": len(unexpected_document_ids),
        "segment_type_counts": dict(segment_type_counts.most_common()),
        "parser_route_counts": dict(parser_route_counts.most_common()),
        "missing_document_samples": list(sorted(missing_document_ids))[:20],
        "issue_samples": issue_samples,
        "passed": passed,
    }
