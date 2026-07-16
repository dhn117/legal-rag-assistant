from __future__ import annotations

import re
from dataclasses import is_dataclass, replace
from typing import Any

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from legal_rag.answering.safety import SafeAnswerResult
from legal_rag.context import ContextPack
from legal_rag.core.config import PROJECT_ROOT


class AnswerStructureSettings(BaseSettings):
    """答案结构化配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="ANSWER_STRUCTURE_",
        env_ignore_empty=True,
        extra="ignore",
    )

    enable: bool = True
    include_legal_basis: bool = True
    include_application_notes: bool = True
    max_basis_items: int = 3

    @field_validator("max_basis_items")
    @classmethod
    def validate_max_basis_items(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("ANSWER_STRUCTURE_MAX_BASIS_ITEMS 必须大于 0")
        return value


DISCLAIMER_PATTERN = re.compile(r"提示：以上仅为法律信息参考，不构成正式法律意见。")


def split_disclaimer(
    answer: str,
) -> tuple[str, str]:
    match = DISCLAIMER_PATTERN.search(answer)

    if match is None:
        return answer.strip(), ""

    body = answer[: match.start()].strip()
    disclaimer = match.group(0).strip()

    return body, disclaimer


def is_structured_answer(
    answer: str,
) -> bool:
    stripped = answer.strip()

    return stripped.startswith("结论：") and "法律依据：" in stripped


def first_non_empty_line(
    text: str,
) -> str:
    for line in text.splitlines():
        normalized = line.strip()

        if normalized:
            return normalized

    return ""


def remaining_body_after_first_line(
    text: str,
) -> str:
    lines = text.splitlines()
    result: list[str] = []
    skipped_first = False

    for line in lines:
        normalized = line.strip()

        if not skipped_first:
            if normalized:
                skipped_first = True
            continue

        result.append(line.rstrip())

    return "\n".join(result).strip()


def extract_used_citations_from_safe_answer(
    safe_answer: SafeAnswerResult,
) -> tuple[str, ...]:
    citation_validation = safe_answer.citation_validation

    if citation_validation is None:
        return ()

    return tuple(citation_validation.used_citations)


def evidence_basis_items(
    *,
    context_pack: ContextPack,
    preferred_citations: tuple[str, ...],
    max_items: int,
) -> tuple[str, ...]:
    payload = context_pack.to_dict()
    evidence = payload.get("evidence", [])

    if not isinstance(evidence, list):
        return ()

    evidence_by_citation: dict[str, dict[str, Any]] = {}

    for item in evidence:
        if not isinstance(item, dict):
            continue

        citation_id = str(item.get("citation_id", "")).strip()

        if citation_id:
            evidence_by_citation[citation_id] = item

    ordered_citations: list[str] = []

    for citation_id in preferred_citations:
        if citation_id in evidence_by_citation and citation_id not in ordered_citations:
            ordered_citations.append(citation_id)

    if not ordered_citations:
        for item in evidence:
            if not isinstance(item, dict):
                continue

            citation_id = str(item.get("citation_id", "")).strip()

            if citation_id and citation_id not in ordered_citations:
                ordered_citations.append(citation_id)

            if len(ordered_citations) >= max_items:
                break

    basis_items: list[str] = []

    for citation_id in ordered_citations[:max_items]:
        item = evidence_by_citation.get(citation_id)

        if item is None:
            continue

        title = str(item.get("title", "")).strip()
        article_number = item.get("article_number")

        if article_number is None:
            article = ""
        else:
            article = str(article_number).strip()

        if title and article:
            basis_items.append(f"- [{citation_id}] 《{title}》{article}。")
        elif title:
            basis_items.append(f"- [{citation_id}] 《{title}》。")
        else:
            basis_items.append(f"- [{citation_id}] 当前检索证据。")

    return tuple(basis_items)


def build_application_notes(
    *,
    query: str,
) -> tuple[str, ...]:
    notes = ["- 本回答基于当前检索到的现行有效法律依据。"]

    if any(term in query for term in ("试用期", "劳动合同", "用工")):
        notes.append("- 具体适用仍需结合劳动合同期限、实际履行情况、用工形式等事实。")
    else:
        notes.append("- 具体适用仍需结合案件事实和适用地域。")

    return tuple(notes)


def structure_answer_text(
    *,
    final_answer: str,
    query: str,
    context_pack: ContextPack,
    used_citations: tuple[str, ...],
    settings: AnswerStructureSettings,
) -> str:
    if not settings.enable:
        return final_answer

    if is_structured_answer(final_answer):
        return final_answer

    body, disclaimer = split_disclaimer(final_answer)
    conclusion = first_non_empty_line(body)

    if not conclusion:
        return final_answer

    remaining_body = remaining_body_after_first_line(body)

    sections: list[str] = [f"结论：{conclusion}"]

    if remaining_body:
        sections.append("具体说明：")
        sections.append(remaining_body)

    if settings.include_legal_basis:
        basis_items = evidence_basis_items(
            context_pack=context_pack,
            preferred_citations=used_citations,
            max_items=settings.max_basis_items,
        )

        if basis_items:
            sections.append("法律依据：")
            sections.extend(basis_items)

    if settings.include_application_notes:
        sections.append("适用说明：")
        sections.extend(build_application_notes(query=query))

    if disclaimer:
        sections.append(disclaimer)

    return "\n\n".join(sections)


def structure_safe_answer(
    *,
    safe_answer: SafeAnswerResult,
    query: str,
    context_pack: ContextPack | None,
    settings: AnswerStructureSettings,
) -> SafeAnswerResult:
    if not settings.enable:
        return safe_answer

    if safe_answer.status != "answered":
        return safe_answer

    if context_pack is None:
        return safe_answer

    structured_answer = structure_answer_text(
        final_answer=safe_answer.final_answer,
        query=query,
        context_pack=context_pack,
        used_citations=extract_used_citations_from_safe_answer(safe_answer),
        settings=settings,
    )

    if structured_answer == safe_answer.final_answer:
        return safe_answer

    if not is_dataclass(safe_answer):
        raise TypeError("SafeAnswerResult 必须是 dataclass 实例")

    return replace(
        safe_answer,
        final_answer=structured_answer,
    )
