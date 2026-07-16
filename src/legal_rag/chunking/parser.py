from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from legal_rag.chunking.numbers import chinese_number_to_int

CN_NUMBER = "零〇一二三四五六七八九十百千万两"

PART_PATTERN = re.compile(
    rf"^(?P<label>第[{CN_NUMBER}\d]+编)"
    rf"(?P<title>.*)$"
)

CHAPTER_PATTERN = re.compile(
    rf"^(?P<label>第[{CN_NUMBER}\d]+章)"
    rf"(?P<title>.*)$"
)

SECTION_PATTERN = re.compile(
    rf"^(?P<label>第[{CN_NUMBER}\d]+节)"
    rf"(?P<title>.*)$"
)

ARTICLE_PATTERN = re.compile(
    rf"^(?P<label>"
    rf"第(?P<number>[{CN_NUMBER}\d]+)条"
    rf"(?:之(?P<suffix>[{CN_NUMBER}\d]+))?"
    rf")"
    rf"(?P<body>.*)$"
)

DECISION_ITEM_PATTERN = re.compile(
    rf"^(?P<label>[{CN_NUMBER}]+、)"
    rf"(?P<body>.*)$"
)

ORDINAL_SECTION_PATTERN = re.compile(
    rf"^(?P<label>[{CN_NUMBER}]+、)"
    rf"\s*(?P<title>[^\n。！？；：]{{1,30}})$"
)

PREAMBLE_PATTERN = re.compile(r"^序\s*言$")


@dataclass(frozen=True)
class ParsedSegment:
    """法律文档解析后得到的结构化段落。"""

    segment_type: str
    segment_index: int
    content: str

    part: str | None = None
    chapter: str | None = None
    section: str | None = None

    article_number: str | None = None
    decision_item_number: str | None = None


@dataclass(frozen=True)
class ArticleCandidate:
    """修正案中的外层条号候选。"""

    line_index: int
    label: str
    number: int


@dataclass(frozen=True)
class NumberedItemCandidate:
    """一、二、三等顶层序号项目候选。"""

    line_index: int
    label: str
    number: int


def next_nonblank_line(
    lines: list[str],
    current_index: int,
) -> str | None:
    """取得当前位置之后的下一条非空行。"""

    for index in range(
        current_index + 1,
        len(lines),
    ):
        candidate = lines[index].strip()

        if candidate:
            return candidate

    return None


def is_ordinal_section_heading(
    lines: list[str],
    line_index: int,
) -> bool:
    """判断“一、管辖”一类行是否为法条分组标题。

    为避免将法条正文内部的一般列举误识别成分组标题，
    只有当该行后面的下一条非空行是正式“第×条”时，
    才将其识别为 section。
    """

    line = lines[line_index].strip()

    if ORDINAL_SECTION_PATTERN.fullmatch(line) is None:
        return False

    following_line = next_nonblank_line(
        lines,
        line_index,
    )

    if following_line is None:
        return False

    return ARTICLE_PATTERN.match(following_line) is not None


def normalize_heading(
    label: str,
    title: str,
) -> str:
    """组合结构编号和标题。"""

    normalized_title = title.strip()

    if normalized_title:
        return f"{label} {normalized_title}"

    return label


def collapse_blank_lines(
    lines: list[str],
) -> list[str]:
    """连续空行最多保留一行，并清理首尾空行。"""

    result: list[str] = []
    previous_blank = False

    for line in lines:
        stripped = line.strip()
        is_blank = not stripped

        if is_blank and previous_blank:
            continue

        result.append(stripped)
        previous_blank = is_blank

    while result and not result[0]:
        result.pop(0)

    while result and not result[-1]:
        result.pop()

    return result


def join_lines(
    lines: list[str],
) -> str:
    """合并正文行，同时保留必要的段落边界。"""

    return "\n".join(collapse_blank_lines(lines)).strip()


def contains_substantive_text(
    lines: list[str],
) -> bool:
    """判断若干行中是否存在值得保留的实质内容。"""

    text = join_lines(lines)

    if not text:
        return False

    text = PREAMBLE_PATTERN.sub("", text)
    text = PART_PATTERN.sub("", text)
    text = CHAPTER_PATTERN.sub("", text)
    text = SECTION_PATTERN.sub("", text)

    return len(text.strip()) >= 10


def parse_standard_document(
    content: str,
) -> list[ParsedSegment]:
    """解析标准法律、行政法规和司法解释。

    支持的结构包括：

    编
    章
    节
    一、管辖
    二、受案范围
    第×条
    """

    lines = content.splitlines()

    segments: list[ParsedSegment] = []

    current_part: str | None = None
    current_chapter: str | None = None
    current_section: str | None = None

    current_article_number: str | None = None
    current_article_lines: list[str] = []

    preamble_lines: list[str] = []
    prefix_lines: list[str] = []

    collecting_preamble = False
    seen_article = False

    def flush_article() -> None:
        """将当前正在收集的法条写入 segments。"""

        nonlocal current_article_number
        nonlocal current_article_lines

        if current_article_number is None:
            return

        article_content = join_lines(current_article_lines)

        if article_content:
            segments.append(
                ParsedSegment(
                    segment_type="article",
                    segment_index=len(segments),
                    content=article_content,
                    part=current_part,
                    chapter=current_chapter,
                    section=current_section,
                    article_number=(current_article_number),
                )
            )

        current_article_number = None
        current_article_lines = []

    def flush_preamble(
        source_lines: list[str],
    ) -> None:
        """将序言或第一条之前的实质性内容写入 segments。"""

        if not contains_substantive_text(source_lines):
            return

        preamble_content = join_lines(source_lines)

        if not preamble_content:
            return

        segments.append(
            ParsedSegment(
                segment_type="preamble",
                segment_index=len(segments),
                content=preamble_content,
                part=current_part,
                chapter=None,
                section=None,
            )
        )

    for line_index, raw_line in enumerate(lines):
        line = raw_line.strip()

        if PREAMBLE_PATTERN.fullmatch(line):
            flush_article()

            collecting_preamble = True
            preamble_lines.append("序言")
            continue

        part_match = PART_PATTERN.match(line)

        if part_match is not None:
            flush_article()

            if collecting_preamble:
                flush_preamble(preamble_lines)
                preamble_lines = []
                collecting_preamble = False

            current_part = normalize_heading(
                part_match.group("label"),
                part_match.group("title"),
            )
            current_chapter = None
            current_section = None
            continue

        chapter_match = CHAPTER_PATTERN.match(line)

        if chapter_match is not None:
            flush_article()

            if collecting_preamble:
                flush_preamble(preamble_lines)
                preamble_lines = []
                collecting_preamble = False

            current_chapter = normalize_heading(
                chapter_match.group("label"),
                chapter_match.group("title"),
            )
            current_section = None
            continue

        section_match = SECTION_PATTERN.match(line)

        if section_match is not None:
            flush_article()

            if collecting_preamble:
                flush_preamble(preamble_lines)
                preamble_lines = []
                collecting_preamble = False

            current_section = normalize_heading(
                section_match.group("label"),
                section_match.group("title"),
            )
            continue

        if is_ordinal_section_heading(
            lines,
            line_index,
        ):
            flush_article()

            if collecting_preamble:
                flush_preamble(preamble_lines)
                preamble_lines = []
                collecting_preamble = False

            current_section = line
            continue

        article_match = ARTICLE_PATTERN.match(line)

        if article_match is not None:
            if collecting_preamble:
                flush_preamble(preamble_lines)
                preamble_lines = []
                collecting_preamble = False

            if not seen_article:
                flush_preamble(prefix_lines)
                prefix_lines = []

            flush_article()

            seen_article = True
            current_article_number = article_match.group("label")
            current_article_lines = [line]
            continue

        if current_article_number is not None:
            current_article_lines.append(line)
            continue

        if collecting_preamble:
            preamble_lines.append(line)
            continue

        if not seen_article:
            prefix_lines.append(line)

    flush_article()

    if collecting_preamble:
        flush_preamble(preamble_lines)

    if not seen_article:
        flush_preamble(prefix_lines)

    return segments


def select_longest_consecutive_articles(
    candidates: list[ArticleCandidate],
) -> list[ArticleCandidate]:
    """选择修正案中最长的连续外层条号序列。

    宪法修正案第五十二条内部可能出现：

    第一百二十三条
    第一百二十四条
    第一百二十五条

    这些是被修改后的宪法条文，不是修正案外层条号。
    本函数通过寻找最长连续序列，保留真正的外层条目。
    """

    if not candidates:
        return []

    best_paths: list[list[int]] = []

    for current_index, current in enumerate(candidates):
        best_path = [current_index]

        for previous_index in range(current_index):
            previous = candidates[previous_index]

            previous_path = best_paths[previous_index]

            if previous.number + 1 == current.number and len(previous_path) + 1 > len(best_path):
                best_path = [
                    *previous_path,
                    current_index,
                ]

        best_paths.append(best_path)

    selected_path = max(
        best_paths,
        key=lambda path: (
            len(path),
            -candidates[path[0]].line_index,
        ),
    )

    return [candidates[index] for index in selected_path]


def parse_amendment_document(
    content: str,
) -> list[ParsedSegment]:
    """解析宪法修正案等带连续外层条号的修正案。"""

    lines = content.splitlines()

    candidates: list[ArticleCandidate] = []

    for line_index, raw_line in enumerate(lines):
        line = raw_line.strip()

        match = ARTICLE_PATTERN.match(line)

        if match is None:
            continue

        number = chinese_number_to_int(match.group("number"))

        if number is None:
            continue

        candidates.append(
            ArticleCandidate(
                line_index=line_index,
                label=match.group("label"),
                number=number,
            )
        )

    boundaries = select_longest_consecutive_articles(candidates)

    if not boundaries:
        return []

    segments: list[ParsedSegment] = []

    prefix_lines = lines[: boundaries[0].line_index]

    if contains_substantive_text(prefix_lines):
        prefix_content = join_lines(prefix_lines)

        if prefix_content:
            segments.append(
                ParsedSegment(
                    segment_type="preamble",
                    segment_index=len(segments),
                    content=prefix_content,
                )
            )

    for index, boundary in enumerate(boundaries):
        start = boundary.line_index

        if index + 1 < len(boundaries):
            end = boundaries[index + 1].line_index
        else:
            end = len(lines)

        segment_content = join_lines(lines[start:end])

        if not segment_content:
            continue

        segments.append(
            ParsedSegment(
                segment_type=("amendment_article"),
                segment_index=len(segments),
                content=segment_content,
                article_number=(boundary.label),
            )
        )

    return segments


def select_longest_consecutive_numbered_items(
    candidates: list[NumberedItemCandidate],
) -> list[NumberedItemCandidate]:
    """选择从“一、”开始的最长连续顶层项目序列。

    例如：

    一、第一项
    二、第二项
    三、第三项

    会被识别为稳定的顶层项目结构。

    只有单个“一、”或者从“二、”开始的偶然列举，
    不足以证明文档使用该结构。
    """

    if not candidates:
        return []

    best_paths: list[list[int]] = []

    for current_index, current in enumerate(candidates):
        best_path = [current_index]

        for previous_index in range(current_index):
            previous = candidates[previous_index]

            previous_path = best_paths[previous_index]

            if previous.number + 1 == current.number and len(previous_path) + 1 > len(best_path):
                best_path = [
                    *previous_path,
                    current_index,
                ]

        best_paths.append(best_path)

    selected_path = max(
        best_paths,
        key=lambda path: (
            len(path),
            -candidates[path[0]].line_index,
        ),
    )

    selected = [candidates[index] for index in selected_path]

    if len(selected) < 2 or selected[0].number != 1:
        return []

    return selected


def _parse_numbered_item_document(
    content: str,
    *,
    segment_type: str,
) -> list[ParsedSegment]:
    """解析以一、二、三为顶层结构的文档。"""

    lines = content.splitlines()

    candidates: list[NumberedItemCandidate] = []

    for line_index, raw_line in enumerate(lines):
        line = raw_line.strip()

        match = DECISION_ITEM_PATTERN.match(line)

        if match is None:
            continue

        label = match.group("label")

        number_text = label.removesuffix("、")

        number = chinese_number_to_int(number_text)

        if number is None:
            continue

        candidates.append(
            NumberedItemCandidate(
                line_index=line_index,
                label=label,
                number=number,
            )
        )

    boundaries = select_longest_consecutive_numbered_items(candidates)

    if not boundaries:
        return []

    segments: list[ParsedSegment] = []

    prefix_lines = lines[: boundaries[0].line_index]

    if contains_substantive_text(prefix_lines):
        prefix_content = join_lines(prefix_lines)

        if prefix_content:
            segments.append(
                ParsedSegment(
                    segment_type="preamble",
                    segment_index=len(segments),
                    content=prefix_content,
                )
            )

    for index, boundary in enumerate(boundaries):
        start = boundary.line_index

        if index + 1 < len(boundaries):
            end = boundaries[index + 1].line_index
        else:
            end = len(lines)

        item_content = join_lines(lines[start:end])

        if not item_content:
            continue

        segments.append(
            ParsedSegment(
                segment_type=segment_type,
                segment_index=len(segments),
                content=item_content,
                decision_item_number=(boundary.label),
            )
        )

    return segments


def parse_decision_document(
    content: str,
) -> list[ParsedSegment]:
    """解析修改决定、废止决定及其他决定。"""

    return _parse_numbered_item_document(
        content,
        segment_type="decision_item",
    )


def parse_enumerated_document(
    content: str,
) -> list[ParsedSegment]:
    """解析非决定类文档中的一、二、三顶层结构。"""

    return _parse_numbered_item_document(
        content,
        segment_type="enumerated_item",
    )


def parse_fallback_document(
    content: str,
) -> list[ParsedSegment]:
    """为无法识别稳定结构的文档提供兜底段落。"""

    cleaned = content.strip()

    if not cleaned:
        return []

    return [
        ParsedSegment(
            segment_type="fallback",
            segment_index=0,
            content=cleaned,
        )
    ]


def parse_document(
    document: dict[str, Any],
) -> tuple[str, list[ParsedSegment]]:
    """根据文档形式和正文结构选择解析路线。

    路线优先级：

    1. 修正案
    2. 修改决定、废止决定及其他决定
    3. 标准法条结构
    4. 通用一、二、三序号结构
    5. fallback
    """

    content = str(
        document.get(
            "content",
            "",
        )
    ).strip()

    document_form = str(
        document.get(
            "document_form",
            "",
        )
    )

    if not content:
        return "empty", []

    if document_form == "amendment":
        amendment_segments = parse_amendment_document(content)

        if amendment_segments:
            return (
                "amendment",
                amendment_segments,
            )

    if document_form in {
        "amending_decision",
        "repealing_decision",
        "amending_and_repealing_decision",
        "decision",
    }:
        decision_segments = parse_decision_document(content)

        if decision_segments:
            return (
                "decision",
                decision_segments,
            )

    standard_segments = parse_standard_document(content)

    has_article = any(segment.segment_type == "article" for segment in standard_segments)

    if has_article:
        return (
            "standard",
            standard_segments,
        )

    enumerated_segments = parse_enumerated_document(content)

    has_enumerated_items = any(
        segment.segment_type == "enumerated_item" for segment in enumerated_segments
    )

    if has_enumerated_items:
        return (
            "enumerated",
            enumerated_segments,
        )

    fallback_segments = parse_fallback_document(content)

    return (
        "fallback",
        fallback_segments,
    )
