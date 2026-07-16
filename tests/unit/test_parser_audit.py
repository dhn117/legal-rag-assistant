from legal_rag.chunking.audit import (
    analyze_fallback_content,
)


def test_inline_article_reference_is_not_structure() -> None:
    content = "根据刑法第三十条和第三十一条的规定，依法追究有关人员的刑事责任。"

    signals = analyze_fallback_content(content)

    assert signals.inline_article_reference_count == 2
    assert signals.article_line_count == 0
    assert signals.has_structural_article_risk is False


def test_multiple_article_lines_are_structure() -> None:
    content = """
第一条 第一条正文。

第二条 第二条正文。
"""

    signals = analyze_fallback_content(content)

    assert signals.article_line_count == 2
    assert signals.has_structural_article_risk is True


def test_enumerated_structure_signal() -> None:
    content = """
一、第一项内容。

二、第二项内容。

三、第三项内容。
"""

    signals = analyze_fallback_content(content)

    assert signals.numbered_item_line_count == 3
    assert signals.has_enumerated_structure is True


def test_ascii_table_signal() -> None:
    content = """
+----------+----------+
| 法律条文 | 罪名     |
+----------+----------+
| 第一条   | 测试罪名 |
+----------+----------+
"""

    signals = analyze_fallback_content(content)

    assert signals.is_table_like is True
