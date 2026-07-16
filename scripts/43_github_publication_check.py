from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "data/reports/github_publication_check_report.json"

IGNORED_PREFIXES = (
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    "logs",
    "run",
    "tmp",
    "temp",
    "data/raw",
    "data/processed",
    "data/embeddings",
    "data/conversations",
    "data/reports",
    "data/interim",
    "models",
)

DANGEROUS_TRACKED_PREFIXES = (
    ".env",
    "logs/",
    "run/",
    "data/raw/",
    "data/processed/",
    "data/embeddings/",
    "data/conversations/",
    "data/reports/",
    "data/interim/",
    "models/",
)

DANGEROUS_TRACKED_SUFFIXES = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".gguf",
    ".npy",
    ".sqlite3",
    ".db",
    ".log",
    ".pid",
)

SECRET_PATTERNS = {
    "openai_style_key": re.compile(r"\bsk-[A-Za-z0-9][A-Za-z0-9_-]{20,}\b"),
    "bearer_token": re.compile(r"\bBearer\s+[A-Za-z0-9_\-.]{20,}\b"),
    "api_key_assignment": re.compile(
        r"(?i)\b(?:OPENAI_API_KEY|DEEPSEEK_API_KEY|API_KEY)\b"
        r"\s*=\s*['\"]?"
        r"(?!\s*(?:$|your|xxx|example|changeme|<|replace))"
        r"[A-Za-z0-9_\-]{16,}"
    ),
}


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "passed": self.passed,
            "detail": self.detail,
        }


def relative(path: Path) -> str:
    return path.relative_to(PROJECT_ROOT).as_posix()


def is_under_prefix(path: Path, prefixes: tuple[str, ...]) -> bool:
    rel = relative(path)

    return any(rel == prefix or rel.startswith(f"{prefix}/") for prefix in prefixes)


def run_git_command(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )


def is_git_repo() -> bool:
    return (PROJECT_ROOT / ".git").exists()


def check_required_files() -> CheckResult:
    required_files = [
        "README.md",
        ".gitignore",
        ".env.example",
        "scripts/41_run_final_acceptance.py",
        "scripts/42_project_release_check.py",
        "scripts/43_github_publication_check.py",
        "data/evaluation/legal_rag_eval_cases.jsonl",
        "data/evaluation/api_query_routing_eval_cases.jsonl",
        "data/evaluation/api_answer_quality_eval_cases.jsonl",
        "data/evaluation/api_chat_eval_cases.jsonl",
    ]

    missing = [item for item in required_files if not (PROJECT_ROOT / item).is_file()]

    return CheckResult(
        name="required_public_files",
        passed=not missing,
        detail=f"missing={missing}",
    )


def check_docs_absent() -> CheckResult:
    docs_exists = (PROJECT_ROOT / "docs").exists()

    return CheckResult(
        name="docs_directory_absent",
        passed=not docs_exists,
        detail=f"docs_exists={docs_exists}",
    )


def check_gitignore_terms() -> CheckResult:
    path = PROJECT_ROOT / ".gitignore"

    if not path.is_file():
        return CheckResult(
            name="gitignore_terms",
            passed=False,
            detail=".gitignore missing",
        )

    text = path.read_text(encoding="utf-8")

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

    missing = [term for term in required_terms if term not in text]

    return CheckResult(
        name="gitignore_terms",
        passed=not missing,
        detail=f"missing={missing}",
    )


def check_env_example_terms() -> CheckResult:
    path = PROJECT_ROOT / ".env.example"

    if not path.is_file():
        return CheckResult(
            name="env_example_terms",
            passed=False,
            detail=".env.example missing",
        )

    text = path.read_text(encoding="utf-8")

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

    missing = [term for term in required_terms if term not in text]

    return CheckResult(
        name="env_example_terms",
        passed=not missing,
        detail=f"missing={missing}",
    )


def check_readme_terms() -> CheckResult:
    path = PROJECT_ROOT / "README.md"

    if not path.is_file():
        return CheckResult(
            name="readme_terms",
            passed=False,
            detail="README.md missing",
        )

    text = path.read_text(encoding="utf-8")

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

    missing = [term for term in required_terms if term not in text]

    return CheckResult(
        name="readme_terms",
        passed=not missing,
        detail=f"missing={missing}",
    )


def iter_public_candidate_files() -> list[Path]:
    result: list[Path] = []

    for path in PROJECT_ROOT.rglob("*"):
        if not path.is_file():
            continue

        if is_under_prefix(path, IGNORED_PREFIXES):
            continue

        if path.name == ".env":
            continue

        if path.name.startswith(".env.") and path.name != ".env.example":
            continue

        result.append(path)

    return result


def read_text_safely(path: Path) -> str | None:
    try:
        raw = path.read_bytes()
    except OSError:
        return None

    if b"\x00" in raw[:4096]:
        return None

    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def check_secret_patterns() -> CheckResult:
    offenders: list[str] = []

    for path in iter_public_candidate_files():
        text = read_text_safely(path)

        if text is None:
            continue

        for pattern_name, pattern in SECRET_PATTERNS.items():
            for match in pattern.finditer(text):
                line_number = text.count("\n", 0, match.start()) + 1
                offenders.append(f"{relative(path)}:{line_number}:{pattern_name}")

    return CheckResult(
        name="no_secret_patterns_in_public_files",
        passed=not offenders,
        detail=f"offenders={offenders[:20]}, total={len(offenders)}",
    )


def check_large_public_files() -> CheckResult:
    threshold_bytes = 20 * 1024 * 1024
    offenders: list[str] = []

    for path in iter_public_candidate_files():
        try:
            size = path.stat().st_size
        except OSError:
            continue

        if size > threshold_bytes:
            offenders.append(f"{relative(path)}:{size}")

    return CheckResult(
        name="no_large_public_files",
        passed=not offenders,
        detail=f"offenders={offenders}",
    )


def check_gitignore_effective() -> CheckResult:
    if not is_git_repo():
        return CheckResult(
            name="gitignore_effective",
            passed=True,
            detail="not a git repository; skipped",
        )

    paths = [
        ".env",
        "logs/example.log",
        "run/example.pid",
        "data/raw/example.json",
        "data/processed/example.jsonl",
        "data/embeddings/example.npy",
        "data/conversations/conversations.sqlite3",
        "data/reports/report.json",
        "models/model.safetensors",
    ]

    not_ignored: list[str] = []

    for item in paths:
        completed = run_git_command(["check-ignore", "-q", item])
        if completed.returncode != 0:
            not_ignored.append(item)

    return CheckResult(
        name="gitignore_effective",
        passed=not not_ignored,
        detail=f"not_ignored={not_ignored}",
    )


def check_tracked_dangerous_files() -> CheckResult:
    if not is_git_repo():
        return CheckResult(
            name="tracked_dangerous_files",
            passed=True,
            detail="not a git repository; skipped",
        )

    completed = run_git_command(["ls-files", "-z"])

    if completed.returncode != 0:
        return CheckResult(
            name="tracked_dangerous_files",
            passed=False,
            detail=completed.stdout.strip(),
        )

    tracked = [item for item in completed.stdout.split("\x00") if item]

    offenders = [
        item
        for item in tracked
        if item.startswith(DANGEROUS_TRACKED_PREFIXES) or item.endswith(DANGEROUS_TRACKED_SUFFIXES)
    ]

    return CheckResult(
        name="tracked_dangerous_files",
        passed=not offenders,
        detail=f"offenders={offenders[:50]}, total={len(offenders)}",
    )


def check_git_status_visible() -> CheckResult:
    if not is_git_repo():
        return CheckResult(
            name="git_status_visible",
            passed=True,
            detail="not a git repository; skipped",
        )

    completed = run_git_command(["status", "--short"])

    return CheckResult(
        name="git_status_visible",
        passed=completed.returncode == 0,
        detail=completed.stdout.strip() or "working tree clean",
    )


def main() -> None:
    checks = [
        check_required_files(),
        check_docs_absent(),
        check_gitignore_terms(),
        check_env_example_terms(),
        check_readme_terms(),
        check_secret_patterns(),
        check_large_public_files(),
        check_gitignore_effective(),
        check_tracked_dangerous_files(),
        check_git_status_visible(),
    ]

    print("\n===== GitHub Publication Safety Check =====")

    for check in checks:
        status = "PASS" if check.passed else "FAIL"
        print(f"[{status}] {check.name}: {check.detail}")

    passed = all(check.passed for check in checks)

    report = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "passed": passed,
        "checks": [check.to_dict() for check in checks],
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nreport:", REPORT_PATH)
    print("publication_check_passed:", passed)

    if not passed:
        raise SystemExit("\nFAIL：GitHub 发布安全检查未通过。")

    print("\nGITHUB_PUBLICATION_CHECK_STAGE_14D_OK")


if __name__ == "__main__":
    main()
