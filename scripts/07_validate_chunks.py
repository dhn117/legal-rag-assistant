from __future__ import annotations

import argparse
import json
from pathlib import Path

from legal_rag.chunking.validator import (
    validate_chunks,
)
from legal_rag.core.config import get_settings


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()

    parser = argparse.ArgumentParser(description=("验证法条级 Chunk 数据"))

    parser.add_argument(
        "--documents",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--chunks",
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
        "--expected-documents",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--expected-partition",
        type=str,
        default=None,
    )

    settings.ensure_runtime_directories()

    return parser


def main() -> None:
    args = build_parser().parse_args()

    report = validate_chunks(
        document_path=(args.documents.expanduser().resolve()),
        chunk_path=(args.chunks.expanduser().resolve()),
        max_chars=args.max_chars,
        expected_documents=(args.expected_documents),
        expected_partition=(args.expected_partition),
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

    print("\n===== Chunk 验证结果 =====")
    print(f"文档数量：{report['document_count']}")
    print(f"Chunk 数量：{report['chunk_count']}")
    print(f"缺少字段：{report['missing_field_records']}")
    print(f"空正文：{report['empty_content_records']}")
    print(f"重复 Chunk ID：{report['duplicate_chunk_ids']}")
    print(f"超长 Chunk：{report['oversized_chunks']}")
    print(f"法条缺少 article_number：{report['article_chunks_without_number']}")
    print(f"内容哈希异常：{report['content_hash_mismatches']}")
    print(f"文档遗漏：{report['missing_document_ids']}")
    print(f"额外文档：{report['unexpected_document_ids']}")
    print(f"分区异常：{report['partition_mismatches']}")
    print(f"法条末尾疑似分组标题：{report['trailing_ordinal_heading_chunks']}")
    print(f"报告文件：{report_path}")

    if not report["passed"]:
        print("\nFAIL：Chunk 验证失败。")
        raise SystemExit(1)

    print("\nPASS：Chunk 数据验证通过。")


if __name__ == "__main__":
    main()
