from __future__ import annotations

from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from legal_rag.core.config import PROJECT_ROOT


class EvaluationSettings(BaseSettings):
    """RAG 评测报告与回归阈值配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="RAG_EVAL_",
        env_ignore_empty=True,
        extra="ignore",
    )

    min_pass_rate: float = 1.0
    allow_failed_cases: bool = False
    report_json: Path = PROJECT_ROOT / "data/reports/rag_eval_suite_report.json"
    report_markdown: Path = PROJECT_ROOT / "data/reports/rag_eval_suite_report.md"
    failed_cases_jsonl: Path = PROJECT_ROOT / "data/reports/rag_eval_failed_cases.jsonl"
    regression_report_json: Path = PROJECT_ROOT / "data/reports/rag_eval_regression_report.json"
    max_answer_chars: int = 800

    @field_validator("min_pass_rate")
    @classmethod
    def validate_min_pass_rate(cls, value: float) -> float:
        if value < 0 or value > 1:
            raise ValueError("RAG_EVAL_MIN_PASS_RATE 必须位于 0 到 1 之间")
        return value

    @field_validator("max_answer_chars")
    @classmethod
    def validate_max_answer_chars(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("RAG_EVAL_MAX_ANSWER_CHARS 必须大于 0")
        return value

    @field_validator(
        "report_json",
        "report_markdown",
        "failed_cases_jsonl",
        "regression_report_json",
        mode="before",
    )
    @classmethod
    def resolve_path(cls, value: object) -> Path:
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path.resolve()
