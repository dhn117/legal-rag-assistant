from __future__ import annotations

from typing import Self
from urllib.parse import urlparse

from pydantic import (
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)

from legal_rag.core.config import PROJECT_ROOT


class ElasticsearchSettings(BaseSettings):
    """Elasticsearch 客户端与索引配置。"""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_prefix="ELASTICSEARCH_",
        env_ignore_empty=True,
        extra="ignore",
    )

    url: str = "http://127.0.0.1:9200"

    cluster_name: str = "legal-rag-dev"

    expected_major_version: int = 9

    request_timeout_seconds: float = 30.0

    max_retries: int = 3

    verify_certs: bool = False

    username: str | None = None

    password: SecretStr | None = None

    api_key: SecretStr | None = None

    current_index: str = "legal-current-v1-000001"

    read_alias: str = "legal-current-read"

    write_alias: str = "legal-current-write"

    core_read_alias: str = "legal-current-core-read"

    supplemental_read_alias: str = "legal-current-supplemental-read"

    @field_validator("url")
    @classmethod
    def validate_url(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip().rstrip("/")

        parsed = urlparse(normalized)

        if parsed.scheme not in {
            "http",
            "https",
        }:
            raise ValueError("ELASTICSEARCH_URL 必须使用 http 或 https")

        if not parsed.hostname:
            raise ValueError("ELASTICSEARCH_URL 缺少主机名")

        if parsed.username or parsed.password:
            raise ValueError("不要在 ELASTICSEARCH_URL 中直接填写用户名或密码")

        return normalized

    @field_validator("cluster_name")
    @classmethod
    def validate_cluster_name(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("ELASTICSEARCH_CLUSTER_NAME 不能为空")

        return normalized

    @field_validator("username")
    @classmethod
    def normalize_username(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        normalized = value.strip()

        return normalized or None

    @field_validator(
        "password",
        "api_key",
    )
    @classmethod
    def validate_secret(
        cls,
        value: SecretStr | None,
    ) -> SecretStr | None:
        if value is None:
            return None

        if not (value.get_secret_value().strip()):
            raise ValueError("认证凭据不能为空字符串")

        return value

    @field_validator("expected_major_version")
    @classmethod
    def validate_major_version(
        cls,
        value: int,
    ) -> int:
        if value <= 0:
            raise ValueError("Elasticsearch 主版本必须大于 0")

        return value

    @field_validator("max_retries")
    @classmethod
    def validate_max_retries(
        cls,
        value: int,
    ) -> int:
        if value < 0:
            raise ValueError("最大重试次数不能小于 0")

        return value

    @field_validator("request_timeout_seconds")
    @classmethod
    def validate_timeout(
        cls,
        value: float,
    ) -> float:
        if value <= 0:
            raise ValueError("请求超时时间必须大于 0")

        return value

    @field_validator(
        "current_index",
        "read_alias",
        "write_alias",
        "core_read_alias",
        "supplemental_read_alias",
    )
    @classmethod
    def normalize_index_name(
        cls,
        value: str,
    ) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("索引或别名不能为空")

        return normalized

    @model_validator(mode="after")
    def validate_authentication(
        self,
    ) -> Self:
        has_username = self.username is not None

        has_password = self.password is not None

        has_api_key = self.api_key is not None

        if has_username != has_password:
            raise ValueError("username 和 password 必须同时配置")

        if has_api_key and has_username:
            raise ValueError("api_key 与用户名密码认证不能同时配置")

        return self

    @model_validator(mode="after")
    def validate_alias_uniqueness(
        self,
    ) -> Self:
        names = [
            self.current_index,
            self.read_alias,
            self.write_alias,
            self.core_read_alias,
            self.supplemental_read_alias,
        ]

        if len(names) != len(set(names)):
            raise ValueError("物理索引名称和各别名必须互不相同")

        return self
