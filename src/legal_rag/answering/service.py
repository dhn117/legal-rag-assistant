from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from legal_rag.answering.config import (
    AnswerSettings,
)
from legal_rag.context import ContextPack
from legal_rag.generation import (
    ChatMessage,
    GenerationResult,
    LocalQwenGenerator,
)


class AnswerGenerationError(RuntimeError):
    """RAG 回答生成失败。"""


@dataclass(frozen=True, slots=True)
class CitationValidationResult:
    """引用校验结果。"""

    available_citations: tuple[str, ...]
    used_citations: tuple[str, ...]
    invalid_citations: tuple[str, ...]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "available_citations": list(self.available_citations),
            "used_citations": list(self.used_citations),
            "invalid_citations": list(self.invalid_citations),
            "passed": self.passed,
        }


@dataclass(frozen=True, slots=True)
class LegalAnswerResult:
    """最终法律回答结果。"""

    query: str
    raw_answer: str
    final_answer: str
    citation_validation: CitationValidationResult
    generation: GenerationResult
    evidence_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "raw_answer": self.raw_answer,
            "final_answer": self.final_answer,
            "citation_validation": (self.citation_validation.to_dict()),
            "generation": self.generation.to_dict(),
            "evidence_count": self.evidence_count,
        }


def extract_citation_ids(
    text: str,
) -> tuple[str, ...]:
    """从回答文本中提取 C1/C2 形式的引用编号。"""

    found = re.findall(
        r"\[(C\d+)\]",
        text,
    )

    deduplicated: list[str] = []

    for item in found:
        if item not in deduplicated:
            deduplicated.append(item)

    return tuple(deduplicated)


def validate_answer_citations(
    *,
    answer: str,
    context_pack: ContextPack,
    require_citation: bool,
) -> CitationValidationResult:
    available = tuple(item.citation_id for item in context_pack.evidence)

    used = extract_citation_ids(answer)

    invalid = tuple(item for item in used if item not in available)

    if not require_citation:
        passed = len(invalid) == 0

    else:
        passed = bool(used) and len(invalid) == 0

    return CitationValidationResult(
        available_citations=available,
        used_citations=used,
        invalid_citations=invalid,
        passed=passed,
    )


def build_legal_answer_messages(
    *,
    context_pack: ContextPack,
    settings: AnswerSettings,
) -> list[ChatMessage]:
    """构造 Qwen 的 RAG 回答消息。"""

    context_text = context_pack.to_prompt_context(
        include_scores=settings.include_context_scores,
    )

    system_prompt = (
        "你是一个严谨的中文法律信息问答助手。"
        "你必须只依据用户提供的【可用法律证据】回答。"
        "不得编造法律依据、条文、案例、日期或来源。"
        "回答仅作为法律信息参考，不构成正式法律意见。"
    )

    user_prompt = (
        f"{context_text}\n\n"
        "【输出要求】\n"
        "1. 先直接回答用户问题。\n"
        "2. 每个关键法律结论后必须使用证据编号引用，例如 [C1]。\n"
        "3. 没有证据支持的内容不要写。\n"
        "4. 证据不足时明确说“现有证据不足以确定”。\n"
        "5. 最后一行写："
        "“提示：以上仅为法律信息参考，不构成正式法律意见。”\n"
        "\n"
        "请开始回答。"
    )

    return [
        ChatMessage(
            role="system",
            content=system_prompt,
        ),
        ChatMessage(
            role="user",
            content=user_prompt,
        ),
    ]


def ensure_citation_policy(
    *,
    answer: str,
    context_pack: ContextPack,
    settings: AnswerSettings,
) -> str:
    """确保最终回答至少包含一个合法引用。"""

    validation = validate_answer_citations(
        answer=answer,
        context_pack=context_pack,
        require_citation=settings.require_citation,
    )

    if validation.passed:
        return answer

    if not settings.auto_append_fallback_citation or not context_pack.evidence:
        return answer

    first_citation = context_pack.evidence[0].citation_id

    cleaned = answer.strip()

    if not cleaned:
        cleaned = "根据现有证据，可以作出如下法律信息参考。"

    return (
        f"{cleaned}\n\n"
        f"参考依据：[{first_citation}]\n"
        "提示：以上仅为法律信息参考，不构成正式法律意见。"
    )


@dataclass(slots=True)
class LegalRagAnswerGenerator:
    """Context Pack + Qwen 的最终回答生成器。"""

    generator: LocalQwenGenerator
    settings: AnswerSettings

    def generate_answer(
        self,
        *,
        context_pack: ContextPack,
    ) -> LegalAnswerResult:
        if not context_pack.evidence:
            raise AnswerGenerationError("Context Pack 中没有可用证据")

        messages = build_legal_answer_messages(
            context_pack=context_pack,
            settings=self.settings,
        )

        generation = self.generator.generate(
            messages,
            max_new_tokens=self.settings.max_new_tokens,
        )

        raw_answer = generation.text.strip()

        if not raw_answer:
            raise AnswerGenerationError("Qwen 生成回答为空")

        final_answer = ensure_citation_policy(
            answer=raw_answer,
            context_pack=context_pack,
            settings=self.settings,
        )

        citation_validation = validate_answer_citations(
            answer=final_answer,
            context_pack=context_pack,
            require_citation=self.settings.require_citation,
        )

        return LegalAnswerResult(
            query=context_pack.query,
            raw_answer=raw_answer,
            final_answer=final_answer,
            citation_validation=citation_validation,
            generation=generation,
            evidence_count=len(context_pack.evidence),
        )
