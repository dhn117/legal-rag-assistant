from __future__ import annotations

import json
from pathlib import Path

from legal_rag.ingestion.inspector import inspect_dataset


def build_row(
    source_id: str,
    title: str,
    content: str,
) -> dict[str, str]:
    return {
        "id": source_id,
        "title": title,
        "office": "全国人民代表大会常务委员会",
        "publish": "2023-01-01 00:00:00",
        "expiry": "2023-02-01 00:00:00",
        "type": "法律",
        "status": "有效",
        "url": f"https://example.com/{source_id}",
        "download_link_word": "",
        "download_link_html": "",
        "download_link_pdf": "",
        "content": content,
    }


def test_inspect_valid_dataset(tmp_path: Path) -> None:
    dataset_path = tmp_path / "laws.json"

    rows = [
        build_row(
            "law-1",
            "测试法一",
            "第一章 总则\n第一条 测试内容。",
        ),
        build_row(
            "law-2",
            "测试法二",
            "本决定自公布之日起施行。",
        ),
    ]

    dataset_path.write_text(
        json.dumps(rows, ensure_ascii=False),
        encoding="utf-8",
    )

    report = inspect_dataset(dataset_path)

    assert report["passed"] is True
    assert report["record_count"] == 2
    assert report["article_documents"] == 1
    assert report["no_article_documents"] == 1
    assert report["empty_content_records"] == 0
    assert report["duplicate_id_groups"] == 0


def test_duplicate_id_fails(tmp_path: Path) -> None:
    dataset_path = tmp_path / "laws.json"

    rows = [
        build_row(
            "same-id",
            "测试法一",
            "第一条 测试内容。",
        ),
        build_row(
            "same-id",
            "测试法二",
            "第一条 另一内容。",
        ),
    ]

    dataset_path.write_text(
        json.dumps(rows, ensure_ascii=False),
        encoding="utf-8",
    )

    report = inspect_dataset(dataset_path)

    assert report["passed"] is False
    assert report["duplicate_id_groups"] == 1


def test_empty_content_fails(tmp_path: Path) -> None:
    dataset_path = tmp_path / "laws.json"

    rows = [
        build_row(
            "law-empty",
            "空正文测试",
            "",
        )
    ]

    dataset_path.write_text(
        json.dumps(rows, ensure_ascii=False),
        encoding="utf-8",
    )

    report = inspect_dataset(dataset_path)

    assert report["passed"] is False
    assert report["empty_content_records"] == 1
