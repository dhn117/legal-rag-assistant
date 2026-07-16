from legal_rag.chunking.builder import (
    split_segment_content,
)
from legal_rag.chunking.parser import (
    ParsedSegment,
    parse_amendment_document,
    parse_decision_document,
    parse_document,
    parse_enumerated_document,
    parse_standard_document,
)


def test_standard_law_structure() -> None:
    content = """
第一章 总则

第一条 为了测试，制定本法。

第二条 本法适用于测试活动。

第二章 管理制度

第一节 一般规定

第三条 管理机关依法履行职责。

（一）第一项职责；

（二）第二项职责。
"""

    segments = parse_standard_document(content)

    articles = [segment for segment in segments if segment.segment_type == "article"]

    assert len(articles) == 3

    assert articles[0].article_number == "第一条"
    assert articles[0].chapter == "第一章 总则"

    assert articles[2].article_number == "第三条"
    assert articles[2].chapter == "第二章 管理制度"
    assert articles[2].section == "第一节 一般规定"
    assert "（一）第一项职责" in (articles[2].content)


def test_constitution_preamble() -> None:
    content = """
序言

这是第一段序言内容。

这是第二段序言内容。

第一章 总纲

第一条 第一条正文。
"""

    segments = parse_standard_document(content)

    assert segments[0].segment_type == ("preamble")
    assert "第一段序言内容" in (segments[0].content)

    article_segments = [segment for segment in segments if segment.segment_type == "article"]

    assert len(article_segments) == 1


def test_amendment_ignores_nested_articles() -> None:
    content = """
第一条 修改第一部分内容。

第二条 修改第二部分内容。

第三条 增加以下内容：

第一百条 新增条文一。

第一百零一条 新增条文二。
"""

    segments = parse_amendment_document(content)

    articles = [segment for segment in segments if segment.segment_type == "amendment_article"]

    assert len(articles) == 3

    assert [segment.article_number for segment in articles] == [
        "第一条",
        "第二条",
        "第三条",
    ]

    assert "第一百条" in (articles[2].content)
    assert "第一百零一条" in (articles[2].content)


def test_decision_items() -> None:
    content = """
现作出如下决定：

一、修改第一项内容。

（一）内部第一项。

（二）内部第二项。

二、删除第二项内容。
"""

    segments = parse_decision_document(content)

    items = [segment for segment in segments if segment.segment_type == "decision_item"]

    assert len(items) == 2

    assert items[0].decision_item_number == "一、"
    assert "（一）内部第一项" in (items[0].content)

    assert items[1].decision_item_number == "二、"


def test_long_article_is_split() -> None:
    long_body = "测试内容。" * 500

    segment = ParsedSegment(
        segment_type="article",
        segment_index=0,
        article_number="第一条",
        content=(f"第一条 {long_body}"),
    )

    parts = split_segment_content(
        segment=segment,
        max_chars=500,
        overlap_chars=50,
    )

    assert len(parts) > 1
    assert all(len(part) <= 500 for part in parts)
    assert parts[0].startswith("第一条")
    assert parts[1].startswith("第一条（续）")


def test_numbered_section_heading_is_not_part_of_article() -> None:
    content = """
第一条 第一部分内容。

第二条 第二部分内容。

三、诉讼参加人

第三条 第三条正文。

第四条 第四条正文。
"""

    segments = parse_standard_document(content)

    articles = [segment for segment in segments if segment.segment_type == "article"]

    assert len(articles) == 4

    second_article = articles[1]
    third_article = articles[2]
    fourth_article = articles[3]

    assert "三、诉讼参加人" not in second_article.content

    assert third_article.section == "三、诉讼参加人"

    assert fourth_article.section == "三、诉讼参加人"


def test_generic_enumerated_document() -> None:
    content = """
一、第一项法律解释内容。

本项内部还有补充说明。

二、第二项法律解释内容。

三、第三项法律解释内容。
"""

    segments = parse_enumerated_document(content)

    items = [segment for segment in segments if segment.segment_type == "enumerated_item"]

    assert len(items) == 3

    assert [item.decision_item_number for item in items] == [
        "一、",
        "二、",
        "三、",
    ]

    assert "内部还有补充说明" in (items[0].content)


def test_interpretation_uses_enumerated_route() -> None:
    document = {
        "document_form": "interpretation",
        "content": ("一、第一项解释。\n\n二、第二项解释。\n\n三、第三项解释。"),
    }

    route, segments = parse_document(document)

    assert route == "enumerated"

    assert len([segment for segment in segments if segment.segment_type == "enumerated_item"]) == 3


def test_inline_article_reference_stays_fallback() -> None:
    document = {
        "document_form": "interpretation",
        "content": (
            "根据刑法第三十条的规定，"
            "有关单位实施危害社会的行为，"
            "对组织、策划和实施人员"
            "依法追究刑事责任。"
        ),
    }

    route, segments = parse_document(document)

    assert route == "fallback"
    assert len(segments) == 1
    assert segments[0].segment_type == "fallback"


def test_single_numbered_item_is_not_enough() -> None:
    content = """
正文说明。

一、这里只有单独一个项目。
"""

    segments = parse_enumerated_document(content)

    assert segments == []
