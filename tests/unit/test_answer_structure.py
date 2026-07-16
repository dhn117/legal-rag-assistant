from legal_rag.answering.structure import (
    AnswerStructureSettings,
    build_application_notes,
    first_non_empty_line,
    is_structured_answer,
    remaining_body_after_first_line,
    split_disclaimer,
)


def test_split_disclaimer() -> None:
    body, disclaimer = split_disclaimer(
        "试用期最长不得超过六个月。[C1]\n\n提示：以上仅为法律信息参考，不构成正式法律意见。"
    )

    assert body == "试用期最长不得超过六个月。[C1]"
    assert disclaimer == "提示：以上仅为法律信息参考，不构成正式法律意见。"


def test_is_structured_answer() -> None:
    assert is_structured_answer(
        "结论：试用期最长不得超过六个月。[C1]\n\n法律依据：\n- [C1] 《劳动合同法》第十九条。"
    )

    assert not is_structured_answer("试用期最长不得超过六个月。[C1]")


def test_first_non_empty_line() -> None:
    assert first_non_empty_line("\n\n  第一行  \n第二行") == "第一行"


def test_remaining_body_after_first_line() -> None:
    result = remaining_body_after_first_line(
        "违法约定试用期的法律责任主要包括两个方面：\n\n"
        "1. 由劳动行政部门责令改正 [C1]。\n"
        "2. 向劳动者支付赔偿金 [C1]。"
    )

    assert "责令改正" in result
    assert "赔偿金" in result


def test_build_application_notes_labor_query() -> None:
    notes = build_application_notes(query="劳动合同试用期最长多久")

    assert "现行有效法律依据" in notes[0]
    assert "劳动合同期限" in notes[1]


def test_answer_structure_settings() -> None:
    settings = AnswerStructureSettings()

    assert settings.enable is True
    assert settings.max_basis_items > 0
