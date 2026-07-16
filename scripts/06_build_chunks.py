from __future__ import annotations

import argparse
from pathlib import Path

from legal_rag.chunking.builder import (
    build_chunks,
)
from legal_rag.core.config import get_settings


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()

    parser = argparse.ArgumentParser(description=("将法律文档解析为法条级 Chunk"))

    parser.add_argument(
        "dataset",
        type=Path,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--max-chars",
        type=int,
        default=1800,
    )

    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=180,
    )

    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
    )

    # 保证配置对象已正常初始化。
    settings.ensure_runtime_directories()

    return parser


def main() -> None:
    args = build_parser().parse_args()

    report = build_chunks(
        input_path=(args.dataset.expanduser().resolve()),
        output_path=(args.output.expanduser().resolve()),
        report_path=(args.report.expanduser().resolve()),
        max_chars=args.max_chars,
        overlap_chars=(args.overlap_chars),
        progress_every=(args.progress_every),
    )

    print("\n===== 法律 Chunk 构建结果 =====")
    print(f"文档数量：{report['document_count']}")
    print(f"Chunk 数量：{report['chunk_count']}")
    print(f"未生成 Chunk 的文档：{report['documents_without_chunks']}")
    print(f"发生二次拆分的段落：{report['split_segment_count']}")
    print(f"最短 Chunk：{report['min_chunk_chars']}")
    print(f"最长 Chunk：{report['max_chunk_chars']}")
    print(f"平均 Chunk：{report['average_chunk_chars']}")

    print("\n解析路线：")

    for name, count in report["parser_route_counts"].items():
        print(f"  {name}: {count}")

    print("\nSegment 类型：")

    for name, count in report["segment_type_counts"].items():
        print(f"  {name}: {count}")

    print(f"\n报告文件：{args.report.resolve()}")

    if not report["passed"]:
        print("\nFAIL：Chunk 构建存在异常。")
        raise SystemExit(1)

    print("\nPASS：法律 Chunk 构建完成。")


if __name__ == "__main__":
    main()
