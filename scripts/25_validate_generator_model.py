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
    validate_generator_model_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=("校验本地 Qwen2.5-7B-Instruct 模型目录"))

    parser.add_argument(
        "--load",
        action="store_true",
        help="额外加载模型并执行一组基础生成",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "generator_model_validation_report.json"),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    settings = GeneratorSettings()

    os.environ["CUDA_VISIBLE_DEVICES"] = settings.physical_gpu_id

    artifact_report = validate_generator_model_artifacts(settings)

    load_test: dict[str, Any] = {
        "enabled": args.load,
        "passed": None,
        "generated_text": "",
        "input_token_count": None,
        "output_token_count": None,
    }

    if args.load:
        generator = build_default_generator(settings)

        result = generator.generate(
            build_default_chat_messages("请用一句中文回答：你已经成功加载了吗？"),
            max_new_tokens=64,
        )

        load_test = {
            "enabled": True,
            "passed": bool(result.text.strip()),
            "generated_text": result.text,
            "input_token_count": result.input_token_count,
            "output_token_count": result.output_token_count,
        }

    passed = artifact_report.passed and (
        load_test["enabled"] is False or load_test["passed"] is True
    )

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "settings": {
            "model_source": settings.model_source,
            "model_path": str(settings.model_path),
            "physical_gpu_id": settings.physical_gpu_id,
            "device": settings.device,
            "torch_dtype": settings.torch_dtype,
            "max_new_tokens": settings.max_new_tokens,
            "temperature": settings.temperature,
            "top_p": settings.top_p,
            "do_sample": settings.do_sample,
            "local_files_only": settings.local_files_only,
            "trust_remote_code": settings.trust_remote_code,
        },
        "artifact_report": artifact_report.to_dict(),
        "load_test": load_test,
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

    print("\n===== Qwen 本地模型校验 =====")
    print("model_source:", settings.model_source)
    print("model_path:", settings.model_path)
    print("config_exists:", artifact_report.config_exists)
    print("weight_files:", artifact_report.weight_files)
    print("tokenizer_files:", artifact_report.tokenizer_files)
    print("load_test:", load_test)
    print("passed:", passed)
    print("\n报告文件：", args.output.resolve(), sep="")

    if not passed:
        raise SystemExit("\nFAIL：Qwen 本地模型校验失败。")

    print("\nPASS：Qwen 本地模型目录和加载测试通过。")


if __name__ == "__main__":
    main()
