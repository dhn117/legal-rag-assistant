from __future__ import annotations

import argparse
from pathlib import Path

from legal_rag.core.config import get_settings
from legal_rag.ingestion.pipeline import (
    normalize_dataset,
)


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()

    parser = argparse.ArgumentParser(description=("将法律 JSON 数组标准化为 JSONL"))

    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=settings.raw_dataset_path,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(settings.data_dir / "interim" / "normalized_documents.jsonl"),
    )

    parser.add_argument(
        "--rejected",
        type=Path,
        default=(settings.data_dir / "interim" / "rejected_documents.jsonl"),
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=(settings.report_dir / "normalization_report.json"),
    )

    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    report = normalize_dataset(
        source_path=(args.dataset.expanduser().resolve()),
        output_path=(args.output.expanduser().resolve()),
        rejected_path=(args.rejected.expanduser().resolve()),
        report_path=(args.report.expanduser().resolve()),
        progress_every=args.progress_every,
    )

    print("\n===== 法律数据标准化结果 =====")
    print(f"处理总数：{report['processed_count']}")
    print(f"成功数量：{report['accepted_count']}")
    print(f"拒绝数量：{report['rejected_count']}")
    print(f"删除目录：{report['toc_removed_count']}")
    print(f"提取修订说明：{report['revision_note_count']}")

    print("\n标准化状态：")
    for name, count in report["status_counts"].items():
        print(f"  {name}: {count}")

    print("\n文档形式：")
    for name, count in report["document_form_counts"].items():
        print(f"  {name}: {count}")

    print(f"\n输出文件：{args.output.resolve()}")
    print(f"拒绝文件：{args.rejected.resolve()}")
    print(f"报告文件：{args.report.resolve()}")

    if not report["passed"]:
        raise SystemExit("FAIL：标准化过程未完整结束")

    print("\nPASS：法律数据标准化完成。")


if __name__ == "__main__":
    main()
