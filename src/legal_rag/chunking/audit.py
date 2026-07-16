from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from legal_rag.chunking.parser import (
    ARTICLE_PATTERN,
    DECISION_ITEM_PATTERN,
    parse_document,
    parse_enumerated_document,
)

INLINE_ARTICLE_REFERENCE_PATTERN = re.compile(
    r"第[零〇一二三四五六七八九十百千万两\d]+条"
    r"(?:之[零〇一二三四五六七八九十百千万两\d]+)?"
)

ASCII_TABLE_LINE_PATTERN = re.compile(
    r"^\s*(?:"
    r"\+[-+=]{3,}(?:\+[-+=]{3,})+\+"
    r"|\|.*\|"
    r")\s*$"
)


@dataclass(frozen=True)
class FallbackSignals:
    """Fallback 正文中的结构信号。"""

    inline_article_reference_count: int
    article_line_count: int
    numbered_item_line_count: int
    has_enumerated_structure: bool
    is_table_like: bool

    @property
    def has_structural_article_risk(
        self,
    ) -> bool:
        # 一个行首“第×条”可能仍然只是标题引用。
        # 两个及以上才视为潜在法条结构遗漏。
        return self.article_line_count >= 2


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


def analyze_fallback_content(
    content: str,
) -> FallbackSignals:
    """区分法条引用与真正的文档结构。"""

    lines = content.splitlines()

    article_line_count = sum(1 for line in lines if ARTICLE_PATTERN.match(line.strip()) is not None)

    numbered_item_line_count = sum(
        1 for line in lines if DECISION_ITEM_PATTERN.match(line.strip()) is not None
    )

    enumerated_segments = parse_enumerated_document(content)

    has_enumerated_structure = any(
        segment.segment_type == "enumerated_item" for segment in enumerated_segments
    )

    table_line_count = sum(1 for line in lines if ASCII_TABLE_LINE_PATTERN.match(line) is not None)

    inline_article_reference_count = len(INLINE_ARTICLE_REFERENCE_PATTERN.findall(content))

    return FallbackSignals(
        inline_article_reference_count=(inline_article_reference_count),
        article_line_count=(article_line_count),
        numbered_item_line_count=(numbered_item_line_count),
        has_enumerated_structure=(has_enumerated_structure),
        is_table_like=table_line_count >= 3,
    )


def build_sample(
    document: dict[str, Any],
    signals: FallbackSignals,
) -> dict[str, Any]:
    return {
        "document_id": document.get("document_id"),
        "title": document.get("title"),
        "document_type": document.get("document_type"),
        "document_form": document.get("document_form"),
        "inline_article_reference_count": (signals.inline_article_reference_count),
        "article_line_count": (signals.article_line_count),
        "numbered_item_line_count": (signals.numbered_item_line_count),
        "is_table_like": (signals.is_table_like),
        "content_preview": str(
            document.get(
                "content",
                "",
            )
        )[:500],
    }


def audit_parser_routes(
    path: Path,
) -> dict[str, Any]:
    document_count = 0
    fallback_count = 0

    fallback_with_inline_reference_count = 0
    structural_article_fallback_count = 0
    enumerated_fallback_count = 0
    table_like_fallback_count = 0

    route_counts: Counter[str] = Counter()
    fallback_type_counts: Counter[str] = Counter()

    structural_article_samples: list[dict[str, Any]] = []

    enumerated_samples: list[dict[str, Any]] = []

    inline_reference_samples: list[dict[str, Any]] = []

    table_like_samples: list[dict[str, Any]] = []

    fallback_samples: list[dict[str, Any]] = []

    for document in iter_jsonl(path):
        document_count += 1

        route, segments = parse_document(document)

        route_counts[route] += 1

        if route != "fallback":
            continue

        fallback_count += 1

        document_type = str(
            document.get(
                "document_type",
                "",
            )
        )

        fallback_type_counts[document_type] += 1

        content = str(
            document.get(
                "content",
                "",
            )
        )

        signals = analyze_fallback_content(content)

        sample = build_sample(
            document,
            signals,
        )

        if len(fallback_samples) < 30:
            fallback_samples.append(sample)

        if signals.inline_article_reference_count > 0:
            fallback_with_inline_reference_count += 1

            if len(inline_reference_samples) < 30:
                inline_reference_samples.append(sample)

        if signals.has_structural_article_risk:
            structural_article_fallback_count += 1

            if len(structural_article_samples) < 30:
                structural_article_samples.append(sample)

        if signals.has_enumerated_structure:
            enumerated_fallback_count += 1

            if len(enumerated_samples) < 30:
                enumerated_samples.append(sample)

        if signals.is_table_like:
            table_like_fallback_count += 1

            if len(table_like_samples) < 30:
                table_like_samples.append(sample)

        # 防止未使用变量被静态检查误判，
        # 同时保留未来对 segment 数量的扩展空间。
        _ = segments

    passed = (
        document_count > 0
        and structural_article_fallback_count == 0
        and enumerated_fallback_count == 0
    )

    return {
        "document_count": document_count,
        "route_counts": dict(route_counts.most_common()),
        "fallback_count": fallback_count,
        "fallback_type_counts": dict(fallback_type_counts.most_common()),
        # 以下是信息项，不作为失败条件。
        "fallback_with_inline_reference_count": (fallback_with_inline_reference_count),
        "table_like_fallback_count": (table_like_fallback_count),
        # 以下两项为阻塞性问题。
        "structural_article_fallback_count": (structural_article_fallback_count),
        "enumerated_fallback_count": (enumerated_fallback_count),
        "structural_article_samples": (structural_article_samples),
        "enumerated_samples": (enumerated_samples),
        "inline_reference_samples": (inline_reference_samples),
        "table_like_samples": (table_like_samples),
        "fallback_samples": (fallback_samples),
        "passed": passed,
    }
