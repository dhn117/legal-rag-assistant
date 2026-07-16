from legal_rag.ingestion.normalizer import (
    normalize_record,
)


def build_row() -> dict[str, str]:
    return {
        "id": "source-001",
        "title": "中华人民共和国测试法",
        "office": "全国人民代表大会常务委员会",
        "publish": "2023-06-28 00:00:00",
        "expiry": "2023-07-01 00:00:00",
        "type": "法律",
        "status": "有效",
        "url": "https://example.com/law",
        "download_link_word": "",
        "download_link_html": "",
        "download_link_pdf": "",
        "content": (
            "中华人民共和国测试法\n\n"
            "> （2023年6月28日通过）\n\n"
            "第一章 总则\n\n"
            "第一条 为了测试，制定本法。"
        ),
    }


def test_normalize_valid_record() -> None:
    normalized, rejected = normalize_record(
        source_index=0,
        row=build_row(),
    )

    assert rejected is None
    assert normalized is not None

    assert normalized["status"] == "effective"
    assert normalized["publication_date"] == "2023-06-28"
    assert normalized["effective_date_candidate"] == "2023-07-01"
    assert normalized["expiration_date"] is None
    assert normalized["document_form"] == "consolidated_text"
    assert normalized["jurisdiction_level"] == "national"
    assert normalized["document_id"].startswith("doc_")


def test_normalize_amendment() -> None:
    row = build_row()
    row["title"] = "中华人民共和国宪法修正案（2018年）"
    row["type"] = "宪法"

    normalized, rejected = normalize_record(
        source_index=0,
        row=row,
    )

    assert rejected is None
    assert normalized is not None
    assert normalized["document_form"] == "amendment"


def test_unknown_status_is_preserved() -> None:
    row = build_row()
    row["status"] = "7"

    normalized, rejected = normalize_record(
        source_index=0,
        row=row,
    )

    assert rejected is None
    assert normalized is not None
    assert normalized["status"] == "unknown"
    assert "unknown_status" in (normalized["quality_flags"])


def test_empty_content_is_rejected() -> None:
    row = build_row()
    row["content"] = ""

    normalized, rejected = normalize_record(
        source_index=0,
        row=row,
    )

    assert normalized is None
    assert rejected is not None
