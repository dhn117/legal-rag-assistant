from __future__ import annotations

import argparse
from pathlib import Path

from legal_rag.core.config import get_settings
from legal_rag.ingestion.enrichment_pipeline import (
    enrich_and_partition,
)


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()

    parser = argparse.ArgumentParser(description=("法律地区识别、版本分组和数据分区"))

    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=(settings.data_dir / "interim" / "normalized_documents.jsonl"),
    )

    parser.add_argument(
        "--output",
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
        default=(settings.report_dir / "enrichment_partition_report.json"),
    )

    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    report = enrich_and_partition(
        input_path=(args.dataset.expanduser().resolve()),
        enriched_output_path=(args.output.expanduser().resolve()),
        partition_dir=(args.partition_dir.expanduser().resolve()),
        report_path=(args.report.expanduser().resolve()),
        progress_every=(args.progress_every),
    )

    print("\n===== 地区、版本和分区结果 =====")
    print(f"处理文档：{report['second_pass_count']}")
    print(f"版本组数量：{report['version_group_count']}")
    print(f"多版本组数量：{report['multi_version_group_count']}")

    print("\n数据分区：")

    for name, count in report["partition_counts"].items():
        print(f"  {name}: {count}")

    print(f"\n报告文件：{args.report.resolve()}")

    if not report["passed"]:
        raise SystemExit("FAIL：地区和版本分区失败")

    print("\nPASS：地区、版本和数据分区完成。")


if __name__ == "__main__":
    main()
