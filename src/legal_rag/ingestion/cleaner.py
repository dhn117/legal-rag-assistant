from __future__ import annotations

import re
from dataclasses import dataclass

CN_NUMBER = "零〇一二三四五六七八九十百千万两"

TOC_LINE_PATTERN = re.compile(r"^目\s*录$")

PANDOC_MARK_PATTERN = re.compile(r"\[([^\]]+)\]\{\.mark\}")

BLOCKQUOTE_PREFIX_PATTERN = re.compile(r"^\s*>\s?")

BACKSLASH_LINE_BREAK_PATTERN = re.compile(r"\\[ \t]*\n")

MULTI_SPACE_PATTERN = re.compile(r"[ \t\u3000]+")

ARTICLE_LINE_PATTERN = re.compile(
    rf"^第[{CN_NUMBER}\d]+条"
    rf"(?:之[{CN_NUMBER}\d]+)?"
)

STRUCTURE_HEADING_PATTERN = re.compile(
    rf"^(?:"
    rf"序\s*言"
    rf"|第[{CN_NUMBER}\d]+编(?:\s+.*)?"
    rf"|第[{CN_NUMBER}\d]+章(?:\s+.*)?"
    rf"|第[{CN_NUMBER}\d]+节(?:\s+.*)?"
    rf")$"
)

DECISION_ITEM_PATTERN = re.compile(rf"^[{CN_NUMBER}]+、")


@dataclass(frozen=True)
class CleaningResult:
    """一份法律正文的清洗结果。"""

    cleaned_text: str
    body_text: str
    revision_note: str | None

    toc_removed: bool
    pandoc_marks_removed: int
    blockquote_lines_removed: int
    backslash_line_breaks_fixed: int


def _collapse_blank_lines(lines: list[str]) -> list[str]:
    """连续空行最多保留一行。"""

    result: list[str] = []
    previous_blank = False

    for line in lines:
        is_blank = not line.strip()

        if is_blank and previous_blank:
            continue

        result.append(line)
        previous_blank = is_blank

    while result and not result[0].strip():
        result.pop(0)

    while result and not result[-1].strip():
        result.pop()

    return result


def _normalize_line(line: str) -> str:
    """清理单行中的无意义格式字符。"""

    line = BLOCKQUOTE_PREFIX_PATTERN.sub("", line)
    line = line.replace("\\<", "<")
    line = line.replace("\\>", ">")
    line = line.strip()
    line = MULTI_SPACE_PATTERN.sub(" ", line)

    return line


def _is_structure_heading(line: str) -> bool:
    return STRUCTURE_HEADING_PATTERN.fullmatch(line.strip()) is not None


def _is_body_marker(line: str) -> bool:
    normalized = line.strip()

    return any(
        [
            _is_structure_heading(normalized),
            ARTICLE_LINE_PATTERN.match(normalized) is not None,
            DECISION_ITEM_PATTERN.match(normalized) is not None,
        ]
    )


def _heading_key(line: str) -> str:
    """生成用于比较目录标题的无空白键。"""

    return re.sub(r"\s+", "", line)


def _is_title_component(
    line: str,
    title: str,
) -> bool:
    """判断某一行是否只是文档标题的一部分。"""

    compact_line = re.sub(r"\s+", "", line)
    compact_title = re.sub(r"\s+", "", title)

    if len(compact_line) < 4:
        return False

    return compact_line in compact_title


def clean_basic_text(
    raw_text: str,
) -> tuple[str, int, int, int]:
    """完成不涉及文档结构的基础字符清洗。"""

    text = raw_text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    pandoc_count = len(PANDOC_MARK_PATTERN.findall(text))
    blockquote_count = sum(1 for line in text.splitlines() if BLOCKQUOTE_PREFIX_PATTERN.match(line))
    backslash_count = len(BACKSLASH_LINE_BREAK_PATTERN.findall(text))

    text = PANDOC_MARK_PATTERN.sub(r"\1", text)

    # Markdown 中行尾反斜杠表示强制换行。
    # 这里删除反斜杠，但保留换行。
    text = BACKSLASH_LINE_BREAK_PATTERN.sub(
        "\n",
        text,
    )

    lines = [_normalize_line(line) for line in text.splitlines()]

    lines = _collapse_blank_lines(lines)

    return (
        "\n".join(lines),
        pandoc_count,
        blockquote_count,
        backslash_count,
    )


def remove_duplicate_table_of_contents(
    text: str,
) -> tuple[str, bool]:
    """删除法律正文开头重复出现的目录。

    主要策略：
    1. 找到“目录”；
    2. 找到目录中的第一个结构标题；
    3. 查找该标题第二次出现的位置；
    4. 第二次出现通常是真正正文的开始。
    """

    lines = text.splitlines()

    toc_index: int | None = None

    for index, line in enumerate(lines):
        if TOC_LINE_PATTERN.fullmatch(line.strip()):
            toc_index = index
            break

    if toc_index is None:
        return text, False

    first_article_index: int | None = None

    for index in range(toc_index + 1, len(lines)):
        if ARTICLE_LINE_PATTERN.match(lines[index].strip()):
            first_article_index = index
            break

    search_end = first_article_index if first_article_index is not None else len(lines)

    first_heading_index: int | None = None
    first_heading_key: str | None = None

    for index in range(toc_index + 1, search_end):
        line = lines[index].strip()

        if _is_structure_heading(line):
            first_heading_index = index
            first_heading_key = _heading_key(line)
            break

    body_start: int | None = None

    if first_heading_index is not None and first_heading_key is not None:
        for index in range(
            first_heading_index + 1,
            len(lines),
        ):
            line = lines[index].strip()

            if _is_structure_heading(line) and _heading_key(line) == first_heading_key:
                body_start = index
                break

    # 某些目录没有完整重复标题。
    # 此时尝试保留第一条之前最近的结构标题。
    if body_start is None and first_article_index is not None:
        nonblank_count = 0

        for index in range(
            first_article_index - 1,
            toc_index,
            -1,
        ):
            line = lines[index].strip()

            if not line:
                continue

            nonblank_count += 1

            if _is_structure_heading(line):
                body_start = index
                break

            if nonblank_count >= 5:
                break

        if body_start is None:
            body_start = first_article_index

    # 无法可靠判断目录结束位置时，不做破坏性删除。
    if body_start is None:
        return text, False

    cleaned_lines = lines[:toc_index] + lines[body_start:]

    cleaned_lines = _collapse_blank_lines(cleaned_lines)

    return "\n".join(cleaned_lines), True


def split_revision_note_and_body(
    text: str,
    title: str,
) -> tuple[str | None, str]:
    """从清洗后的文本中分离版本说明和正式正文。"""

    lines = text.splitlines()

    body_start: int | None = None

    for index, line in enumerate(lines):
        if _is_body_marker(line):
            body_start = index
            break

    # 没有可识别结构的文件保留全文，
    # 后续由非标准文档解析器处理。
    if body_start is None:
        return None, text.strip()

    prefix_lines = lines[:body_start]
    body_lines = lines[body_start:]

    revision_lines: list[str] = []

    for line in prefix_lines:
        normalized = line.strip()

        if not normalized:
            continue

        if _is_title_component(normalized, title):
            continue

        if TOC_LINE_PATTERN.fullmatch(normalized):
            continue

        revision_lines.append(normalized)

    revision_note = "\n".join(revision_lines).strip() if revision_lines else None

    body_lines = _collapse_blank_lines(body_lines)
    body_text = "\n".join(body_lines).strip()

    return revision_note, body_text


def clean_document_content(
    raw_text: str,
    title: str,
) -> CleaningResult:
    """执行一份法律文档的完整正文清洗。"""

    (
        basic_text,
        pandoc_count,
        blockquote_count,
        backslash_count,
    ) = clean_basic_text(raw_text)

    text_without_toc, toc_removed = remove_duplicate_table_of_contents(basic_text)

    revision_note, body_text = split_revision_note_and_body(
        text_without_toc,
        title,
    )

    if not body_text:
        body_text = text_without_toc.strip()

    return CleaningResult(
        cleaned_text=text_without_toc,
        body_text=body_text,
        revision_note=revision_note,
        toc_removed=toc_removed,
        pandoc_marks_removed=pandoc_count,
        blockquote_lines_removed=blockquote_count,
        backslash_line_breaks_fixed=backslash_count,
    )
