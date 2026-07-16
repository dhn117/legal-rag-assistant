from legal_rag.answering.polish import (
    AnswerPolishSettings,
    append_missing_citations_to_first_sentence,
    extract_citation_markers,
    polish_final_answer_text,
    remove_weak_legal_opening,
)


def test_extract_citation_markers() -> None:
    assert extract_citation_markers("根据[C1][C2][C1]") == ("[C1]", "[C2]")


def test_append_missing_citations_to_first_sentence() -> None:
    result = append_missing_citations_to_first_sentence(
        sentence="试用期最长不得超过六个月。",
        citations=("[C1]",),
    )

    assert result == "试用期最长不得超过六个月[C1]。"


def test_remove_weak_legal_opening() -> None:
    result = remove_weak_legal_opening(
        "根据《中华人民共和国劳动合同法》第十九条[C2]的规定，试用期最长不得超过六个月。"
    )

    assert result == "试用期最长不得超过六个月[C2]。"


def test_polish_final_answer_text_answered() -> None:
    result = polish_final_answer_text(
        final_answer=(
            "根据《中华人民共和国劳动合同法》第十九条[C1]的规定，"
            "劳动合同期限不满三个月的，不得约定试用期。\n\n"
            "提示：以上仅为法律信息参考，不构成正式法律意见。"
        ),
        query="劳动合同期限不满三个月可以约定试用期吗",
        status="answered",
        settings=AnswerPolishSettings(),
    )

    assert result.startswith("劳动合同期限不满三个月的，不得约定试用期[C1]。")
    assert "提示：以上仅为法律信息参考" in result


def test_polish_final_answer_text_refused_unchanged() -> None:
    original = "现有证据不足以回答该问题。"

    result = polish_final_answer_text(
        final_answer=original,
        query="今天北京天气怎么样",
        status="refused",
        settings=AnswerPolishSettings(),
    )

    assert result == original
