from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from legal_rag.core.config import PROJECT_ROOT
from legal_rag.generation import (
    GeneratorSettings,
    build_default_chat_messages,
    build_default_generator,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=("本地 Qwen 基础生成 smoke test"))

    parser.add_argument(
        "--prompt",
        type=str,
        default=("请用一句话说明：劳动合同试用期问题应优先依据现行有效法律回答。"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "generator_smoke_report.json"),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    settings = GeneratorSettings()

    os.environ["CUDA_VISIBLE_DEVICES"] = settings.physical_gpu_id

    generator = build_default_generator(settings)

    result = generator.generate(
        build_default_chat_messages(args.prompt),
        max_new_tokens=128,
    )

    checks = {
        "generated_text_not_empty": bool(result.text.strip()),
        "input_token_count_positive": (
            result.input_token_count is not None and result.input_token_count > 0
        ),
        "output_token_count_positive": (
            result.output_token_count is not None and result.output_token_count > 0
        ),
    }

    passed = all(checks.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "model_source": settings.model_source,
        "model_path": str(settings.model_path),
        "device": settings.device,
        "torch_dtype": settings.torch_dtype,
        "prompt": args.prompt,
        "generation": result.to_dict(),
        "checks": checks,
        "passed": passed,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== Qwen Generator Smoke =====")
    print("model_source:", settings.model_source)
    print("model_path:", settings.model_path)
    print("device:", settings.device)
    print("torch_dtype:", settings.torch_dtype)
    print("input_token_count:", result.input_token_count)
    print("output_token_count:", result.output_token_count)
    print("\n生成结果：")
    print(result.text)

    for name, value in checks.items():
        print(f"{name}: {value}")

    print("passed:", passed)
    print("\n报告文件：", args.output.resolve(), sep="")

    if not passed:
        raise SystemExit("\nFAIL：Qwen 基础生成 smoke test 未通过。")

    print("\nPASS：Qwen 本地基础生成测试通过。")


if __name__ == "__main__":
    main()
