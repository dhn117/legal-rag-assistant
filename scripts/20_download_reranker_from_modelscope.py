from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from modelscope import snapshot_download

from legal_rag.core.config import PROJECT_ROOT
from legal_rag.reranking.config import (
    RerankerSettings,
)
from legal_rag.reranking.service import (
    validate_reranker_model_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("从 ModelScope 下载 bge-reranker-v2-m3 到本地固定目录")
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=("删除已有模型目录后重新下载"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "reranker_model_download_report.json"),
    )

    return parser.parse_args()


def list_model_files(
    model_path: Path,
) -> list[str]:
    return sorted(
        str(path.relative_to(model_path)) for path in model_path.rglob("*") if path.is_file()
    )


def main() -> None:
    args = parse_args()

    settings = RerankerSettings()

    model_path = settings.model_path

    if args.force and model_path.exists():
        shutil.rmtree(model_path)

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    downloaded_path = snapshot_download(
        model_id=settings.model_source,
        local_dir=str(model_path),
    )

    artifact_report = validate_reranker_model_artifacts(settings)

    files = list_model_files(model_path)

    passed = Path(downloaded_path).resolve() == model_path.resolve() and artifact_report.passed

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "downloaded_at_utc": (datetime.now(UTC).isoformat()),
        "model_source": (settings.model_source),
        "model_path": str(model_path),
        "downloaded_path": str(downloaded_path),
        "file_count": len(files),
        "files": files,
        "artifact_report": (artifact_report.to_dict()),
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

    print("\n===== ModelScope Reranker 下载 =====")
    print(
        "model_source:",
        settings.model_source,
    )
    print(
        "model_path:",
        model_path,
    )
    print(
        "downloaded_path:",
        downloaded_path,
    )
    print(
        "file_count:",
        len(files),
    )
    print(
        "artifact:",
        artifact_report.to_dict(),
    )
    print("passed:", passed)
    print(
        "\n报告文件：",
        args.output.resolve(),
        sep="",
    )

    if not passed:
        raise SystemExit("\nFAIL：reranker 模型下载或校验失败。")

    print("\nPASS：ModelScope reranker 模型下载并校验通过。")


if __name__ == "__main__":
    main()
