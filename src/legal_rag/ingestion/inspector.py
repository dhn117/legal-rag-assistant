from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import ijson

REQUIRED_FIELDS = {
    "id",
    "title",
    "office",
    "publish",
    "expiry",
    "type",
    "status",
    "url",
    "download_link_word",
    "download_link_html",
    "download_link_pdf",
    "content",
}

CN_NUMBER = "零〇一二三四五六七八九十百千万两"

ARTICLE_PATTERN = re.compile(rf"第[{CN_NUMBER}\d]+条(?:之[{CN_NUMBER}\d]+)?")

TOC_PATTERN = re.compile(r"目[\s　]*录")

PANDOC_MARK_PATTERN = re.compile(r"\[[^\]]+\]\{\.mark\}")

BLOCKQUOTE_PATTERN = re.compile(r"(?m)^\s*>")

BACKSLASH_LINE_PATTERN = re.compile(r"\\\s*\n")


class DatasetInspectionError(RuntimeError):
    """数据集无法完成结构检查。"""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()


def parse_date(value: Any) -> str | None:
    if not isinstance(value, str):
        return None

    value = value.strip()

    if not value:
        return None

    candidate = value[:10]

    try:
        return (
            datetime.strptime(
                candidate,
                "%Y-%m-%d",
            )
            .date()
            .isoformat()
        )
    except ValueError:
        return None


def inspect_dataset(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"数据集不存在：{path}")

    if not path.is_file():
        raise ValueError(f"数据集路径不是文件：{path}")

    record_count = 0
    invalid_record_type_count = 0
    missing_field_records = 0
    empty_content_records = 0

    article_documents = 0
    no_article_documents = 0
    article_pattern_occurrences = 0

    toc_documents = 0
    pandoc_mark_documents = 0
    blockquote_documents = 0
    backslash_documents = 0

    missing_publish_records = 0
    missing_expiry_records = 0
    same_publish_expiry_records = 0

    id_counter: Counter[str] = Counter()
    url_counter: Counter[str] = Counter()
    title_counter: Counter[str] = Counter()
    type_counter: Counter[str] = Counter()
    status_counter: Counter[str] = Counter()
    office_counter: Counter[str] = Counter()
    schema_counter: Counter[str] = Counter()
    missing_field_counter: Counter[str] = Counter()

    publication_dates: list[str] = []
    issue_samples: list[dict[str, Any]] = []

    try:
        with path.open("rb") as file:
            records = ijson.items(file, "item")

            for index, row in enumerate(records):
                record_count += 1

                if not isinstance(row, dict):
                    invalid_record_type_count += 1

                    if len(issue_samples) < 20:
                        issue_samples.append(
                            {
                                "index": index,
                                "issue": "record_is_not_object",
                                "actual_type": type(row).__name__,
                            }
                        )
                    continue

                schema_key = ",".join(sorted(row.keys()))
                schema_counter[schema_key] += 1

                missing_fields = sorted(REQUIRED_FIELDS.difference(row.keys()))

                if missing_fields:
                    missing_field_records += 1
                    missing_field_counter.update(missing_fields)

                    if len(issue_samples) < 20:
                        issue_samples.append(
                            {
                                "index": index,
                                "issue": "missing_fields",
                                "fields": missing_fields,
                            }
                        )

                source_id = str(row.get("id", "") or "").strip()
                title = str(row.get("title", "") or "").strip()
                office = str(row.get("office", "") or "").strip()
                document_type = str(row.get("type", "") or "").strip()
                status = str(row.get("status", "") or "").strip()
                source_url = str(row.get("url", "") or "").strip()
                publish_raw = str(row.get("publish", "") or "").strip()
                expiry_raw = str(row.get("expiry", "") or "").strip()
                content = str(row.get("content", "") or "").strip()

                if source_id:
                    id_counter[source_id] += 1

                if source_url:
                    url_counter[source_url] += 1

                if title:
                    title_counter[title] += 1

                if office:
                    office_counter[office] += 1

                type_counter[document_type or "<EMPTY>"] += 1
                status_counter[status or "<EMPTY>"] += 1

                if not publish_raw:
                    missing_publish_records += 1

                if not expiry_raw:
                    missing_expiry_records += 1

                if publish_raw and expiry_raw and publish_raw == expiry_raw:
                    same_publish_expiry_records += 1

                publish_date = parse_date(publish_raw)

                if publish_date:
                    publication_dates.append(publish_date)

                if not content:
                    empty_content_records += 1

                    if len(issue_samples) < 20:
                        issue_samples.append(
                            {
                                "index": index,
                                "issue": "empty_content",
                                "title": title,
                            }
                        )
                    continue

                article_matches = list(ARTICLE_PATTERN.finditer(content))

                if article_matches:
                    article_documents += 1
                    article_pattern_occurrences += len(article_matches)
                else:
                    no_article_documents += 1

                if TOC_PATTERN.search(content):
                    toc_documents += 1

                if PANDOC_MARK_PATTERN.search(content):
                    pandoc_mark_documents += 1

                if BLOCKQUOTE_PATTERN.search(content):
                    blockquote_documents += 1

                if BACKSLASH_LINE_PATTERN.search(content):
                    backslash_documents += 1

    except Exception as exc:
        raise DatasetInspectionError(
            "无法流式解析 JSON。请确认顶层是 JSON 数组且文件没有被截断。"
        ) from exc

    duplicate_id_groups = sum(1 for count in id_counter.values() if count > 1)
    duplicate_url_groups = sum(1 for count in url_counter.values() if count > 1)
    duplicate_title_groups = sum(1 for count in title_counter.values() if count > 1)

    report: dict[str, Any] = {
        "source_file": str(path.resolve()),
        "file_size_bytes": path.stat().st_size,
        "file_size_mib": round(
            path.stat().st_size / 1024 / 1024,
            2,
        ),
        "file_sha256": file_sha256(path),
        "record_count": record_count,
        "required_fields": sorted(REQUIRED_FIELDS),
        "schema_count": len(schema_counter),
        "schema_distribution": dict(schema_counter.most_common()),
        "invalid_record_type_count": (invalid_record_type_count),
        "missing_field_records": missing_field_records,
        "missing_field_counts": dict(missing_field_counter.most_common()),
        "empty_content_records": empty_content_records,
        "duplicate_id_groups": duplicate_id_groups,
        "duplicate_url_groups": duplicate_url_groups,
        "duplicate_title_groups": duplicate_title_groups,
        "article_documents": article_documents,
        "no_article_documents": no_article_documents,
        "article_pattern_occurrences": (article_pattern_occurrences),
        "toc_documents": toc_documents,
        "pandoc_mark_documents": pandoc_mark_documents,
        "blockquote_documents": blockquote_documents,
        "backslash_documents": backslash_documents,
        "missing_publish_records": missing_publish_records,
        "missing_expiry_records": missing_expiry_records,
        "same_publish_expiry_records": (same_publish_expiry_records),
        "publication_date_min": (min(publication_dates) if publication_dates else None),
        "publication_date_max": (max(publication_dates) if publication_dates else None),
        "type_counts": dict(type_counter.most_common()),
        "status_counts": dict(status_counter.most_common()),
        "office_top_30": dict(office_counter.most_common(30)),
        "duplicate_id_samples": [value for value, count in id_counter.items() if count > 1][:20],
        "duplicate_title_samples": [
            {
                "title": value,
                "count": count,
            }
            for value, count in title_counter.most_common()
            if count > 1
        ][:20],
        "issue_samples": issue_samples,
    }

    critical_failed = any(
        [
            record_count == 0,
            invalid_record_type_count > 0,
            missing_field_records > 0,
            empty_content_records > 0,
            duplicate_id_groups > 0,
        ]
    )

    report["passed"] = not critical_failed

    return report


def write_report(
    report: dict[str, Any],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
