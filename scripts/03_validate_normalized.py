from __future__ import annotations

import argparse
import json
from pathlib import Path

from legal_rag.core.config import get_settings
from legal_rag.ingestion.validator import (
    validate_normalized_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()

    parser = argparse.ArgumentParser(description="验证标准化法律 JSONL")

    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=(settings.data_dir / "interim" / "normalized_documents.jsonl"),
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=(settings.report_dir / "normalized_validation_report.json"),
    )

    parser.add_argument(
        "--expected-records",
        type=int,
        default=22552,
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    report = validate_normalized_dataset(
        path=(args.dataset.expanduser().resolve()),
        expected_records=(args.expected_records),
    )

    report_path = args.report.expanduser().resolve()

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== 标准化数据验证结果 =====")
    print(f"记录数：{report['record_count']}")
    print(f"无效 JSON 行：{report['invalid_json_lines']}")
    print(f"缺少字段：{report['missing_field_records']}")
    print(f"空正文：{report['empty_content_records']}")
    print(f"重复 document_id：{report['duplicate_document_ids']}")
    print(f"状态异常：{report['invalid_status_records']}")
    print(f"内容哈希不一致：{report['content_hash_mismatches']}")
    print(f"正文长度不一致：{report['content_length_mismatches']}")
    print(f"报告文件：{report_path}")

    if not report["passed"]:
        print("\nFAIL：标准化数据验证失败。")
        raise SystemExit(1)

    print("\nPASS：标准化数据验证通过。")


if __name__ == "__main__":
    main()
