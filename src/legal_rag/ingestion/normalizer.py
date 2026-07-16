from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from legal_rag.ingestion.cleaner import (
    ARTICLE_LINE_PATTERN,
    clean_document_content,
)

STATUS_MAPPING = {
    "有效": "effective",
    "已修改": "amended",
    "已废止": "repealed",
    "尚未生效": "not_yet_effective",
    "7": "unknown",
}

HARD_REQUIRED_FIELDS = {
    "id",
    "title",
    "content",
}

LOCAL_DOCUMENT_TYPE = "地方性法规"


def _string(value: object) -> str:
    if value is None:
        return ""

    return str(value).strip()


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _normalize_text_field(value: object) -> str:
    text = _string(value)

    return re.sub(r"\s+", " ", text).strip()


def parse_date(value: object) -> str | None:
    raw_value = _string(value)

    if not raw_value:
        return None

    candidate = raw_value[:10]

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


def detect_document_form(
    title: str,
    document_type: str,
) -> str:
    """根据标题和原始类型识别文档形式。"""

    if "修正案" in title:
        return "amendment"

    if document_type == "修改、废止的决定":
        has_modify = "修改" in title
        has_repeal = "废止" in title

        if has_modify and has_repeal:
            return "amending_and_repealing_decision"

        if has_repeal:
            return "repealing_decision"

        return "amending_decision"

    if document_type in {
        "有关法律问题和重大问题的决定",
    }:
        return "decision"

    if document_type in {
        "司法解释",
        "法律解释",
    }:
        return "interpretation"

    if "决定" in title:
        return "decision"

    return "consolidated_text"


def detect_jurisdiction_level(
    document_type: str,
) -> str:
    if document_type == LOCAL_DOCUMENT_TYPE:
        return "local"

    return "national"


def build_document_id(source_id: str) -> str:
    digest = _sha256(source_id)

    return f"doc_{digest[:24]}"


def build_rejection(
    source_index: int,
    row: Mapping[str, Any],
    reasons: list[str],
) -> dict[str, Any]:
    return {
        "source_index": source_index,
        "source_id": _string(row.get("id")),
        "title": _string(row.get("title")),
        "reasons": reasons,
    }


def normalize_record(
    source_index: int,
    row: Mapping[str, Any],
) -> tuple[
    dict[str, Any] | None,
    dict[str, Any] | None,
]:
    """把原始法律记录转换为统一文档结构。"""

    missing_hard_fields = [
        field for field in sorted(HARD_REQUIRED_FIELDS) if not _string(row.get(field))
    ]

    if missing_hard_fields:
        return (
            None,
            build_rejection(
                source_index,
                row,
                ["missing_or_empty:" + ",".join(missing_hard_fields)],
            ),
        )

    source_id = _string(row["id"])
    title = _normalize_text_field(row["title"])
    raw_content = _string(row["content"])

    authority = _normalize_text_field(row.get("office"))
    document_type = _normalize_text_field(row.get("type"))
    status_raw = _normalize_text_field(row.get("status"))

    raw_publish = _string(row.get("publish"))
    raw_expiry = _string(row.get("expiry"))

    publication_date = parse_date(raw_publish)
    effective_date_candidate = parse_date(raw_expiry)

    status = STATUS_MAPPING.get(
        status_raw,
        "unknown",
    )

    cleaning_result = clean_document_content(
        raw_text=raw_content,
        title=title,
    )

    body_text = cleaning_result.body_text.strip()

    if not body_text:
        return (
            None,
            build_rejection(
                source_index,
                row,
                ["empty_content_after_cleaning"],
            ),
        )

    quality_flags: list[str] = []

    if status == "unknown":
        quality_flags.append("unknown_status")

    if not raw_publish:
        quality_flags.append("missing_publication_date")
    elif publication_date is None:
        quality_flags.append("invalid_publication_date")

    if not raw_expiry:
        quality_flags.append("missing_effective_date_candidate")
    elif effective_date_candidate is None:
        quality_flags.append("invalid_effective_date_candidate")

    if cleaning_result.toc_removed:
        quality_flags.append("toc_removed")

    if cleaning_result.revision_note:
        quality_flags.append("revision_note_extracted")

    if not any(ARTICLE_LINE_PATTERN.match(line.strip()) for line in body_text.splitlines()):
        quality_flags.append("no_article_line_marker")

    document_form = detect_document_form(
        title=title,
        document_type=document_type,
    )

    jurisdiction_level = detect_jurisdiction_level(document_type)

    document: dict[str, Any] = {
        "schema_version": "1.0",
        "document_id": build_document_id(source_id),
        "source_index": source_index,
        "source_id": source_id,
        "title": title,
        "authority": authority,
        "document_type": document_type,
        "document_form": document_form,
        "status_raw": status_raw,
        "status": status,
        "raw_publish": raw_publish or None,
        "publication_date": publication_date,
        "raw_expiry": raw_expiry or None,
        "effective_date_candidate": (effective_date_candidate),
        # 暂时不把原始 expiry 理解成失效日期。
        "expiration_date": None,
        "jurisdiction_level": (jurisdiction_level),
        # 地区识别将在下一阶段单独完成。
        "region_name": None,
        "source_url": _string(row.get("url")),
        "download_urls": {
            "word": _string(row.get("download_link_word")),
            "html": _string(row.get("download_link_html")),
            "pdf": _string(row.get("download_link_pdf")),
        },
        "revision_note": (cleaning_result.revision_note),
        "content": body_text,
        "content_char_count": len(body_text),
        "content_hash": _sha256(body_text),
        "raw_content_hash": _sha256(raw_content),
        "quality_flags": sorted(set(quality_flags)),
        "normalization": {
            "toc_removed": (cleaning_result.toc_removed),
            "pandoc_marks_removed": (cleaning_result.pandoc_marks_removed),
            "blockquote_lines_removed": (cleaning_result.blockquote_lines_removed),
            "backslash_line_breaks_fixed": (cleaning_result.backslash_line_breaks_fixed),
        },
    }

    return document, None
