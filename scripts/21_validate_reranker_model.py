from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from legal_rag.core.config import PROJECT_ROOT
from legal_rag.reranking import (
    RerankerSettings,
    build_default_reranker,
    validate_reranker_model_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=("校验本地 bge-reranker-v2-m3 模型目录"))

    parser.add_argument(
        "--load",
        action="store_true",
        help=("额外加载模型并执行一组真实打分"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "reranker_model_validation_report.json"),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    settings = RerankerSettings()

    os.environ["CUDA_VISIBLE_DEVICES"] = settings.physical_gpu_id

    artifact_report = validate_reranker_model_artifacts(settings)

    load_test: dict[str, Any] = {
        "enabled": args.load,
        "passed": None,
        "scores": [],
    }

    if args.load:
        reranker = build_default_reranker(settings)

        positive = (
            "劳动合同期限三个月以上不满一年的，"
            "试用期不得超过一个月；劳动合同期限"
            "一年以上不满三年的，试用期不得超过二个月；"
            "三年以上固定期限和无固定期限的劳动合同，"
            "试用期不得超过六个月。"
        )

        negative = "公司注册资本应当依法登记，市场主体登记机关依照法律法规办理。"

        scores = reranker.predict_scores(
            query="劳动合同试用期最长多久",
            documents=[
                DocumentLike(positive),
                DocumentLike(negative),
            ],
        )

        load_test = {
            "enabled": True,
            "passed": (len(scores) == 2 and scores[0] > scores[1]),
            "scores": scores,
        }

    passed = artifact_report.passed and (
        load_test["enabled"] is False or load_test["passed"] is True
    )

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": (datetime.now(UTC).isoformat()),
        "settings": {
            "model_source": (settings.model_source),
            "model_path": str(settings.model_path),
            "physical_gpu_id": (settings.physical_gpu_id),
            "device": settings.device,
            "batch_size": settings.batch_size,
            "max_length": settings.max_length,
            "final_top_k": settings.final_top_k,
            "local_files_only": (settings.local_files_only),
        },
        "artifact_report": (artifact_report.to_dict()),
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

    print("\n===== Reranker 本地模型校验 =====")
    print(
        "model_source:",
        settings.model_source,
    )
    print(
        "model_path:",
        settings.model_path,
    )
    print(
        "config_exists:",
        artifact_report.config_exists,
    )
    print(
        "weight_files:",
        artifact_report.weight_files,
    )
    print(
        "tokenizer_files:",
        artifact_report.tokenizer_files,
    )
    print("load_test:", load_test)
    print("passed:", passed)
    print(
        "\n报告文件：",
        args.output.resolve(),
        sep="",
    )

    if not passed:
        raise SystemExit("\nFAIL：reranker 本地模型校验失败。")

    print("\nPASS：reranker 本地模型目录和加载测试通过。")


class DocumentLike:
    """模型加载测试用的最小 Document 替身。"""

    def __init__(
        self,
        page_content: str,
    ) -> None:
        self.page_content = page_content


if __name__ == "__main__":
    main()
