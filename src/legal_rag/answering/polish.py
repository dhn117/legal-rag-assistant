from __future__ import annotations

import re
from dataclasses import is_dataclass, replace

from pydantic_settings import BaseSettings, SettingsConfigDict

from legal_rag.answering.safety import SafeAnswerResult
from legal_rag.core.config import PROJECT_ROOT


class AnswerPolishSettings(BaseSettings):
    """答案质量润色配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="ANSWER_POLISH_",
        env_ignore_empty=True,
        extra="ignore",
    )

    enable: bool = True
    direct_first_sentence: bool = True
    remove_weak_legal_opening: bool = True


WEAK_LEGAL_OPENING_PATTERN = re.compile(
    r"^(?P<opening>根据|依据|按照)"
    r"(?P<basis>[^，,。；;\n]{0,120})"
    r"(?:的)?规定"
    r"[，,：:]\s*"
    r"(?P<body>.+)$"
)


def extract_citation_markers(
    text: str,
) -> tuple[str, ...]:
    return tuple(dict.fromkeys(re.findall(r"\[C\d+\]", text)))


def append_missing_citations_to_first_sentence(
    *,
    sentence: str,
    citations: tuple[str, ...],
) -> str:
    if not citations:
        return sentence

    existing = set(extract_citation_markers(sentence))
    missing = [citation for citation in citations if citation not in existing]

    if not missing:
        return sentence

    suffix = "".join(missing)

    if sentence.endswith(("。", "！", "？")):
        return sentence[:-1] + suffix + sentence[-1]

    return sentence + suffix


def remove_weak_legal_opening(
    first_line: str,
) -> str:
    match = WEAK_LEGAL_OPENING_PATTERN.match(first_line.strip())

    if match is None:
        return first_line

    basis = match.group("basis")
    body = match.group("body").strip()

    if not body:
        return first_line

    citations = extract_citation_markers(basis)

    return append_missing_citations_to_first_sentence(
        sentence=body,
        citations=citations,
    )


def polish_first_line(
    *,
    text: str,
    query: str,
    settings: AnswerPolishSettings,
) -> str:
    del query

    if not settings.enable or not settings.direct_first_sentence:
        return text

    lines = text.splitlines()

    if not lines:
        return text

    first_index = None

    for index, line in enumerate(lines):
        if line.strip():
            first_index = index
            break

    if first_index is None:
        return text

    original_first_line = lines[first_index]
    polished_first_line = original_first_line

    if settings.remove_weak_legal_opening:
        polished_first_line = remove_weak_legal_opening(polished_first_line)

    lines[first_index] = polished_first_line

    return "\n".join(lines)


def polish_final_answer_text(
    *,
    final_answer: str,
    query: str,
    status: str,
    settings: AnswerPolishSettings,
) -> str:
    if status != "answered":
        return final_answer

    return polish_first_line(
        text=final_answer,
        query=query,
        settings=settings,
    )


def polish_safe_answer(
    *,
    safe_answer: SafeAnswerResult,
    query: str,
    settings: AnswerPolishSettings,
) -> SafeAnswerResult:
    if not settings.enable:
        return safe_answer

    polished_answer = polish_final_answer_text(
        final_answer=safe_answer.final_answer,
        query=query,
        status=safe_answer.status,
        settings=settings,
    )

    if polished_answer == safe_answer.final_answer:
        return safe_answer

    if not is_dataclass(safe_answer):
        raise TypeError("SafeAnswerResult 必须是 dataclass 实例")

    return replace(
        safe_answer,
        final_answer=polished_answer,
    )
