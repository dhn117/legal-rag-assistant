from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True, slots=True)
class ReleaseCheck:
    name: str
    passed: bool
    detail: str


def path_exists_check(
    name: str,
    path: Path,
    *,
    should_exist: bool = True,
) -> ReleaseCheck:
    exists = path.exists()
    passed = exists is should_exist
    expected = "exist" if should_exist else "not exist"

    return ReleaseCheck(
        name=name,
        passed=passed,
        detail=f"{path.relative_to(PROJECT_ROOT)} exists={exists}, expected={expected}",
    )


def file_contains_check(
    name: str,
    path: Path,
    required_terms: list[str],
) -> ReleaseCheck:
    if not path.is_file():
        return ReleaseCheck(
            name=name,
            passed=False,
            detail=f"{path.relative_to(PROJECT_ROOT)} is missing",
        )

    text = path.read_text(encoding="utf-8")
    missing = [term for term in required_terms if term not in text]

    return ReleaseCheck(
        name=name,
        passed=not missing,
        detail=f"missing_terms={missing}",
    )


def gitignore_check() -> ReleaseCheck:
    path = PROJECT_ROOT / ".gitignore"
    required_terms = [
        ".env",
        "logs/",
        "run/",
        "data/raw/",
        "data/interim/",
        "data/processed/",
        "data/embeddings/",
        "data/conversations/",
        "data/reports/",
        "!data/evaluation/",
        "*.safetensors",
        "*.bin",
        "*.npy",
        "*.bak",
    ]

    return file_contains_check(
        name="gitignore_required_terms",
        path=path,
        required_terms=required_terms,
    )


def env_example_check() -> ReleaseCheck:
    path = PROJECT_ROOT / ".env.example"
    required_terms = [
        "ELASTICSEARCH_URL",
        "EMBEDDING_MODEL_PATH",
        "RERANKER_MODEL_PATH",
        "GENERATOR_MODEL_PATH",
        "RETRIEVAL_BM25_TOP_K",
        "ANSWER_STRUCTURE_ENABLE",
        "CONVERSATION_STORE_PATH",
        "API_REQUEST_TIMEOUT_SECONDS",
    ]

    return file_contains_check(
        name="env_example_required_terms",
        path=path,
        required_terms=required_terms,
    )


def readme_check() -> ReleaseCheck:
    path = PROJECT_ROOT / "README.md"
    required_terms = [
        "法律领域多轮 RAG 智能问答系统",
        "核心能力",
        "技术栈",
        "项目结构",
        "数据分区设计",
        "RAG 流程",
        "API 使用",
        "项目边界",
        "免责声明",
        "不构成正式法律意见",
    ]

    return file_contains_check(
        name="readme_required_terms",
        path=path,
        required_terms=required_terms,
    )


def evaluation_files_check() -> ReleaseCheck:
    evaluation_dir = PROJECT_ROOT / "data/evaluation"
    required_files = [
        "legal_rag_eval_cases.jsonl",
        "api_query_routing_eval_cases.jsonl",
        "api_answer_quality_eval_cases.jsonl",
        "api_chat_eval_cases.jsonl",
    ]

    missing = [name for name in required_files if not (evaluation_dir / name).is_file()]

    return ReleaseCheck(
        name="evaluation_files_present",
        passed=not missing,
        detail=f"missing_files={missing}",
    )


def no_secrets_check() -> ReleaseCheck:
    suspicious_patterns = [
        "sk-",
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "api_key =",
        "API_KEY =",
    ]

    paths = [
        PROJECT_ROOT / "README.md",
        PROJECT_ROOT / ".env.example",
    ]

    offenders: list[str] = []

    for path in paths:
        if not path.is_file():
            continue

        text = path.read_text(encoding="utf-8")

        for pattern in suspicious_patterns:
            if pattern in text:
                offenders.append(f"{path.relative_to(PROJECT_ROOT)}:{pattern}")

    return ReleaseCheck(
        name="no_obvious_secret_in_public_docs",
        passed=not offenders,
        detail=f"offenders={offenders}",
    )


def git_status_check() -> ReleaseCheck:
    git_dir = PROJECT_ROOT / ".git"

    if not git_dir.exists():
        return ReleaseCheck(
            name="git_status",
            passed=True,
            detail="not a git repository; skipped",
        )

    completed = subprocess.run(
        ["git", "status", "--short"],
        cwd=PROJECT_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )

    output = completed.stdout.strip()

    return ReleaseCheck(
        name="git_status_visible",
        passed=completed.returncode == 0,
        detail=output or "working tree clean",
    )


def main() -> None:
    checks = [
        path_exists_check("readme_exists", PROJECT_ROOT / "README.md"),
        path_exists_check("docs_absent", PROJECT_ROOT / "docs", should_exist=False),
        path_exists_check("gitignore_exists", PROJECT_ROOT / ".gitignore"),
        path_exists_check("env_example_exists", PROJECT_ROOT / ".env.example"),
        gitignore_check(),
        env_example_check(),
        readme_check(),
        evaluation_files_check(),
        no_secrets_check(),
        git_status_check(),
    ]

    print("\n===== Project Release Check =====")

    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}: {check.detail}")

    passed = all(check.passed for check in checks)

    print("\nrelease_check_passed:", passed)

    if not passed:
        raise SystemExit("\nFAIL：项目发布前检查未通过。")

    print("\nPROJECT_RELEASE_CHECK_STAGE_14C_OK")


if __name__ == "__main__":
    main()
