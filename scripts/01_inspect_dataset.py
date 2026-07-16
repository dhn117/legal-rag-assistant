from __future__ import annotations

import argparse
from pathlib import Path

from legal_rag.core.config import get_settings
from legal_rag.ingestion.inspector import (
    inspect_dataset,
    write_report,
)


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()

    parser = argparse.ArgumentParser(description="流式检查法律 JSON 数据集")

    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=settings.raw_dataset_path,
        help="原始 laws.json 路径",
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=(settings.report_dir / "raw_dataset_report.json"),
        help="检查报告保存路径",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    report = inspect_dataset(args.dataset.expanduser().resolve())

    write_report(
        report,
        args.report.expanduser().resolve(),
    )

    print("\n===== 法律数据集体检结果 =====")
    print(f"文件：{report['source_file']}")
    print(f"文件大小：{report['file_size_mib']} MiB")
    print(f"记录总数：{report['record_count']}")
    print(f"缺少字段的记录：{report['missing_field_records']}")
    print(f"正文为空的记录：{report['empty_content_records']}")
    print(f"重复 ID 组：{report['duplicate_id_groups']}")
    print(f"重复 URL 组：{report['duplicate_url_groups']}")
    print(f"重复标题组：{report['duplicate_title_groups']}")
    print(f"包含法条结构的文件：{report['article_documents']}")
    print(f"没有法条结构的文件：{report['no_article_documents']}")
    print(f"目录文件：{report['toc_documents']}")
    print(f"Pandoc 标记文件：{report['pandoc_mark_documents']}")
    print(f"Markdown 引用文件：{report['blockquote_documents']}")
    print(f"最早公布日期：{report['publication_date_min']}")
    print(f"最晚公布日期：{report['publication_date_max']}")

    print("\n文档类型：")
    for name, count in report["type_counts"].items():
        print(f"  {name}: {count}")

    print("\n时效状态：")
    for name, count in report["status_counts"].items():
        print(f"  {name}: {count}")

    print(f"\n报告已保存：{args.report.resolve()}")

    if not report["passed"]:
        print("\nFAIL：存在关键数据结构问题。")
        raise SystemExit(1)

    print("\nPASS：原始数据集基础结构检查通过。")


if __name__ == "__main__":
    main()
