from __future__ import annotations

import argparse
import json
from pathlib import Path

from legal_rag.chunking.audit import (
    audit_parser_routes,
)
from legal_rag.core.config import get_settings


def build_parser() -> argparse.ArgumentParser:
    settings = get_settings()

    parser = argparse.ArgumentParser(description="审计法律文档解析路线")

    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=(settings.data_dir / "interim" / "partitions" / "current_core.jsonl"),
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=(settings.report_dir / "parser_route_audit.json"),
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    report = audit_parser_routes(args.dataset.expanduser().resolve())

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

    print("\n===== 解析路线审计 =====")

    print(f"文档总数：{report['document_count']}")

    print("\n解析路线：")

    for name, count in report["route_counts"].items():
        print(f"  {name}: {count}")

    print(f"\nFallback 文档：{report['fallback_count']}")

    print(f"Fallback 中仅含法条引用：{report['fallback_with_inline_reference_count']}")

    print(f"Fallback 中表格型文档：{report['table_like_fallback_count']}")

    print(f"疑似遗漏的法条结构：{report['structural_article_fallback_count']}")

    print(f"疑似遗漏的序号结构：{report['enumerated_fallback_count']}")

    print("\nFallback 类型分布：")

    for name, count in report["fallback_type_counts"].items():
        print(f"  {name}: {count}")

    print(f"\n报告文件：{report_path}")

    if not report["passed"]:
        print("\nFAIL：仍有未被正确识别的法条或序号结构。")
        raise SystemExit(1)

    print("\nPASS：解析路线审计通过。")


if __name__ == "__main__":
    main()
