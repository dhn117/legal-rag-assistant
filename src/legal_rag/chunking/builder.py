from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from legal_rag.chunking.parser import (
    ParsedSegment,
    parse_document,
)

SENTENCE_BOUNDARY_PATTERN = re.compile(r"(?<=[。！？；])")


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


def split_oversized_unit(
    unit: str,
    limit: int,
) -> list[str]:
    if len(unit) <= limit:
        return [unit]

    sentences = [
        sentence.strip() for sentence in (SENTENCE_BOUNDARY_PATTERN.split(unit)) if sentence.strip()
    ]

    result: list[str] = []

    for sentence in sentences:
        if len(sentence) <= limit:
            result.append(sentence)
            continue

        for start in range(
            0,
            len(sentence),
            limit,
        ):
            result.append(sentence[start : start + limit])

    return result


def build_text_units(
    text: str,
    limit: int,
) -> list[str]:
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(
            r"\n{2,}",
            text,
        )
        if paragraph.strip()
    ]

    if not paragraphs:
        paragraphs = [text.strip()]

    units: list[str] = []

    for paragraph in paragraphs:
        units.extend(
            split_oversized_unit(
                paragraph,
                limit,
            )
        )

    return units


def joined_length(
    units: list[str],
) -> int:
    if not units:
        return 0

    return sum(len(unit) for unit in units) + 2 * (len(units) - 1)


def tail_overlap_units(
    units: list[str],
    overlap_chars: int,
) -> list[str]:
    if overlap_chars <= 0:
        return []

    selected: list[str] = []

    for unit in reversed(units):
        candidate = [unit, *selected]

        if joined_length(candidate) > overlap_chars:
            break

        selected = candidate

    # 避免下一段完全等于上一段，造成死循环。
    if selected == units:
        return []

    return selected


def pack_units(
    units: list[str],
    limit: int,
    overlap_chars: int,
) -> list[str]:
    pieces: list[str] = []
    current: list[str] = []

    for unit in units:
        if not current:
            current = [unit]
            continue

        candidate = [
            *current,
            unit,
        ]

        if joined_length(candidate) <= limit:
            current.append(unit)
            continue

        pieces.append("\n\n".join(current))

        overlap_units = tail_overlap_units(
            current,
            overlap_chars,
        )

        while (
            overlap_units
            and joined_length(
                [
                    *overlap_units,
                    unit,
                ]
            )
            > limit
        ):
            overlap_units.pop(0)

        current = [
            *overlap_units,
            unit,
        ]

    if current:
        pieces.append("\n\n".join(current))

    return pieces


def strip_leading_label(
    content: str,
    label: str,
) -> str:
    if content.startswith(label):
        return content[len(label) :].lstrip()

    return content


def split_segment_content(
    segment: ParsedSegment,
    max_chars: int,
    overlap_chars: int,
) -> list[str]:
    content = segment.content.strip()

    if len(content) <= max_chars:
        return [content]

    label = segment.article_number or segment.decision_item_number

    if label:
        body = strip_leading_label(
            content,
            label,
        )

        continuation_prefix = f"{label}（续）\n"

        body_limit = max(
            100,
            max_chars - len(continuation_prefix),
        )

        units = build_text_units(
            body,
            body_limit,
        )

        pieces = pack_units(
            units,
            body_limit,
            overlap_chars,
        )

        result: list[str] = []

        for part_index, piece in enumerate(pieces):
            if part_index == 0:
                chunk_content = (f"{label} {piece}").strip()
            else:
                chunk_content = (f"{continuation_prefix}{piece}").strip()

            result.append(chunk_content)

        return result

    units = build_text_units(
        content,
        max_chars,
    )

    return pack_units(
        units,
        max_chars,
        overlap_chars,
    )


def build_retrieval_text(
    document: dict[str, Any],
    segment: ParsedSegment,
    content: str,
) -> str:
    lines: list[str] = [
        f"《{document['title']}》",
    ]

    document_type = str(
        document.get(
            "document_type",
            "",
        )
    )

    authority = str(
        document.get(
            "authority",
            "",
        )
    )

    status_raw = str(
        document.get(
            "status_raw",
            "",
        )
    )

    if document_type:
        lines.append(f"文件类型：{document_type}")

    if authority:
        lines.append(f"制定机关：{authority}")

    if status_raw:
        lines.append(f"效力状态：{status_raw}")

    region_name = str(
        document.get(
            "region_name",
            "",
        )
        or ""
    )

    if region_name and region_name != "全国":
        lines.append(f"适用地区：{region_name}")

    for heading in (
        segment.part,
        segment.chapter,
        segment.section,
        segment.article_number,
        segment.decision_item_number,
    ):
        if heading:
            lines.append(heading)

    lines.append(content)

    return "\n".join(lines)


def build_chunk_id(
    document_id: str,
    segment_type: str,
    segment_index: int,
    part_index: int,
    content_hash: str,
) -> str:
    raw_key = "|".join(
        [
            document_id,
            segment_type,
            str(segment_index),
            str(part_index),
            content_hash,
        ]
    )

    digest = sha256_text(raw_key)

    return f"chk_{digest[:32]}"


def build_chunk_record(
    *,
    document: dict[str, Any],
    parser_route: str,
    segment: ParsedSegment,
    part_index: int,
    content: str,
    chunk_index_in_document: int,
) -> dict[str, Any]:
    content_hash = sha256_text(content)

    document_id = str(document["document_id"])

    return {
        "schema_version": "1.0",
        "chunk_id": build_chunk_id(
            document_id=document_id,
            segment_type=(segment.segment_type),
            segment_index=(segment.segment_index),
            part_index=part_index,
            content_hash=content_hash,
        ),
        "document_id": document_id,
        "source_id": document["source_id"],
        "source_index": (document["source_index"]),
        "title": document["title"],
        "canonical_title": (document["canonical_title"]),
        "authority": document["authority"],
        "document_type": (document["document_type"]),
        "document_form": (document["document_form"]),
        "status": document["status"],
        "status_raw": (document["status_raw"]),
        "publication_date": (document["publication_date"]),
        "effective_date_candidate": (document["effective_date_candidate"]),
        "jurisdiction_level": (document["jurisdiction_level"]),
        "region_name": (document["region_name"]),
        "province_name": (document["province_name"]),
        "region_level": (document["region_level"]),
        "version_group_id": (document["version_group_id"]),
        "is_latest_effective_in_group": (document["is_latest_effective_in_group"]),
        "dataset_partition": (document["dataset_partition"]),
        "parser_route": parser_route,
        "segment_type": (segment.segment_type),
        "segment_index": (segment.segment_index),
        "part_index": part_index,
        "chunk_index_in_document": (chunk_index_in_document),
        "part": segment.part,
        "chapter": segment.chapter,
        "section": segment.section,
        "article_number": (segment.article_number),
        "decision_item_number": (segment.decision_item_number),
        "content": content,
        "content_char_count": len(content),
        "content_hash": content_hash,
        "retrieval_text": (
            build_retrieval_text(
                document,
                segment,
                content,
            )
        ),
        "source_url": (document["source_url"]),
    }


def build_chunks(
    *,
    input_path: Path,
    output_path: Path,
    report_path: Path,
    max_chars: int = 1800,
    overlap_chars: int = 180,
    progress_every: int = 100,
) -> dict[str, Any]:
    if max_chars < 300:
        raise ValueError("max_chars 不能小于 300")

    if overlap_chars < 0:
        raise ValueError("overlap_chars 不能小于 0")

    if overlap_chars >= max_chars:
        raise ValueError("overlap_chars 必须小于 max_chars")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temp_path = output_path.with_name(f"{output_path.name}.tmp")

    temp_path.unlink(missing_ok=True)

    document_count = 0
    chunk_count = 0
    documents_without_chunks = 0
    split_segment_count = 0

    total_chunk_chars = 0
    min_chunk_chars: int | None = None
    max_chunk_chars = 0

    parser_route_counts: Counter[str] = Counter()
    segment_type_counts: Counter[str] = Counter()

    document_without_chunk_samples: list[dict[str, Any]] = []

    try:
        with temp_path.open(
            "w",
            encoding="utf-8",
        ) as output_file:
            for document in iter_jsonl(input_path):
                document_count += 1

                parser_route, segments = parse_document(document)

                parser_route_counts[parser_route] += 1

                document_chunk_count = 0

                for segment in segments:
                    segment_parts = split_segment_content(
                        segment=segment,
                        max_chars=max_chars,
                        overlap_chars=(overlap_chars),
                    )

                    if len(segment_parts) > 1:
                        split_segment_count += 1

                    for (
                        part_index,
                        chunk_content,
                    ) in enumerate(segment_parts):
                        chunk = build_chunk_record(
                            document=document,
                            parser_route=(parser_route),
                            segment=segment,
                            part_index=(part_index),
                            content=(chunk_content),
                            chunk_index_in_document=(document_chunk_count),
                        )

                        output_file.write(
                            json.dumps(
                                chunk,
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                        content_length = len(chunk_content)

                        chunk_count += 1
                        document_chunk_count += 1
                        total_chunk_chars += content_length

                        max_chunk_chars = max(
                            max_chunk_chars,
                            content_length,
                        )

                        if min_chunk_chars is None or content_length < min_chunk_chars:
                            min_chunk_chars = content_length

                        segment_type_counts[segment.segment_type] += 1

                if document_chunk_count == 0:
                    documents_without_chunks += 1

                    if len(document_without_chunk_samples) < 20:
                        document_without_chunk_samples.append(
                            {
                                "document_id": (document["document_id"]),
                                "title": (document["title"]),
                                "parser_route": (parser_route),
                            }
                        )

                if progress_every > 0 and document_count % progress_every == 0:
                    print(
                        f"已处理文档：{document_count}，已生成 Chunk：{chunk_count}",
                        flush=True,
                    )

        os.replace(
            temp_path,
            output_path,
        )

    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    average_chunk_chars = (
        round(
            total_chunk_chars / chunk_count,
            2,
        )
        if chunk_count
        else 0.0
    )

    report: dict[str, Any] = {
        "input_path": str(input_path.resolve()),
        "output_path": str(output_path.resolve()),
        "document_count": document_count,
        "chunk_count": chunk_count,
        "documents_without_chunks": (documents_without_chunks),
        "split_segment_count": (split_segment_count),
        "parser_route_counts": dict(parser_route_counts.most_common()),
        "segment_type_counts": dict(segment_type_counts.most_common()),
        "min_chunk_chars": (min_chunk_chars or 0),
        "max_chunk_chars": (max_chunk_chars),
        "average_chunk_chars": (average_chunk_chars),
        "max_chars_setting": max_chars,
        "overlap_chars_setting": (overlap_chars),
        "document_without_chunk_samples": (document_without_chunk_samples),
        "passed": (
            document_count > 0
            and chunk_count > 0
            and documents_without_chunks == 0
            and max_chunk_chars <= max_chars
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
