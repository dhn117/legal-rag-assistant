from __future__ import annotations

import argparse
import json
from pathlib import Path

from legal_rag.core.config import get_settings
from legal_rag.ingestion.partition_validator import (
    validate_partitions,
)


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()

    parser = argparse.ArgumentParser(description="验证法律版本和分区数据")

    parser.add_argument(
        "--enriched",
        type=Path,
        default=(settings.data_dir / "interim" / "enriched_documents.jsonl"),
    )

    parser.add_argument(
        "--partition-dir",
        type=Path,
        default=(settings.data_dir / "interim" / "partitions"),
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=(settings.report_dir / "partition_validation_report.json"),
    )

    parser.add_argument(
        "--expected-records",
        type=int,
        default=22552,
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    report = validate_partitions(
        enriched_path=(args.enriched.expanduser().resolve()),
        partition_dir=(args.partition_dir.expanduser().resolve()),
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

    print("\n===== 数据分区验证结果 =====")
    print(f"增强数据数量：{report['enriched_record_count']}")
    print(f"分区数据数量：{report['partition_record_count']}")
    print(f"重复分区 ID：{report['duplicate_partition_ids']}")
    print(f"无效分区记录：{report['invalid_partition_rows']}")
    print(f"未进入分区：{report['missing_from_partitions']}")
    print(f"意外分区记录：{report['unexpected_partition_ids']}")

    print("\n分区数量：")

    for name, count in report["partition_counts"].items():
        print(f"  {name}: {count}")

    print(f"\n报告文件：{report_path}")

    if not report["passed"]:
        print("\nFAIL：分区验证失败。")
        raise SystemExit(1)

    print("\nPASS：所有数据分区验证通过。")


if __name__ == "__main__":
    main()
