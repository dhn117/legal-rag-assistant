from legal_rag.ingestion.cleaner import (
    clean_document_content,
)


def test_clean_standard_law() -> None:
    raw_text = """
中华人民共和国测试法

> （2023年1月1日通过）\\

目　　录

第一章　总则

第二章　管理

第一章　总则

第一条　为了测试，制定本法。

第二条　实施[惩]{.mark}罚。
"""

    result = clean_document_content(
        raw_text=raw_text,
        title="中华人民共和国测试法",
    )

    assert result.toc_removed is True
    assert "目 录" not in result.body_text
    assert result.body_text.startswith("第一章 总则")
    assert "第一条 为了测试" in (result.body_text)
    assert "实施惩罚" in result.body_text
    assert "{.mark}" not in result.body_text
    assert result.revision_note is not None
    assert "2023年1月1日通过" in (result.revision_note)
