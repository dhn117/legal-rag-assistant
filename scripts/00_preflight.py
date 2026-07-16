from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from legal_rag.core.config import PROJECT_ROOT, get_settings


def check_python_version() -> tuple[bool, str]:
    version = sys.version_info
    passed = (3, 11) <= (version.major, version.minor) < (3, 13)

    return (
        passed,
        (f"当前 Python：{version.major}.{version.minor}.{version.micro}；要求 >=3.11,<3.13"),
    )


def check_file(path: Path, name: str) -> tuple[bool, str]:
    return path.exists(), f"{name}：{path}"


def check_env_not_tracked() -> tuple[bool, str]:
    if not (PROJECT_ROOT / ".git").exists():
        return True, "尚未初始化 Git，暂时跳过 .env 跟踪检查"

    process = subprocess.run(
        ["git", "ls-files", "--error-unmatch", ".env"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    tracked = process.returncode == 0

    return not tracked, ".env 不允许被 Git 跟踪"


def main() -> None:
    settings = get_settings()

    checks: list[tuple[str, bool, str, bool]] = []

    python_passed, python_message = check_python_version()
    checks.append(("python-version", python_passed, python_message, True))

    env_passed, env_message = check_file(
        PROJECT_ROOT / ".env",
        ".env",
    )
    checks.append(("env-file", env_passed, env_message, True))

    gitignore_passed, gitignore_message = check_file(
        PROJECT_ROOT / ".gitignore",
        ".gitignore",
    )
    checks.append(
        (
            "gitignore",
            gitignore_passed,
            gitignore_message,
            True,
        )
    )

    dataset_passed, dataset_message = check_file(
        settings.raw_dataset_path,
        "原始法律数据集",
    )
    checks.append(
        (
            "raw-dataset",
            dataset_passed,
            dataset_message,
            True,
        )
    )

    qwen_passed, qwen_message = check_file(
        settings.qwen_model_path,
        "Qwen 模型目录",
    )
    checks.append(
        (
            "qwen-model-path",
            qwen_passed,
            qwen_message,
            False,
        )
    )

    env_tracked_passed, env_tracked_message = check_env_not_tracked()
    checks.append(
        (
            "env-not-tracked",
            env_tracked_passed,
            env_tracked_message,
            True,
        )
    )

    print("\n===== Legal RAG 环境自检 =====")
    print(f"项目根目录：{PROJECT_ROOT}")
    print(f"允许使用的物理 GPU：{settings.physical_gpu_id}")

    critical_failed = False

    for name, passed, message, critical in checks:
        status = "PASS" if passed else "FAIL"
        level = "必要" if critical else "提示"

        print(f"[{status}] [{level}] {name}: {message}")

        if critical and not passed:
            critical_failed = True

    if critical_failed:
        print("\n阶段 0 检查失败，请先处理 FAIL 项。")
        raise SystemExit(1)

    print("\nPASS：阶段 0 工程基础检查通过。")


if __name__ == "__main__":
    main()
