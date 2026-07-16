import pytest
from pydantic import ValidationError

from legal_rag.search.config import (
    ElasticsearchSettings,
)


def test_valid_elasticsearch_settings() -> None:
    settings = ElasticsearchSettings(
        url="http://127.0.0.1:9200/",
        cluster_name="legal-rag-test",
        expected_major_version=9,
        request_timeout_seconds=10,
        max_retries=2,
    )

    assert settings.url == "http://127.0.0.1:9200"

    assert settings.cluster_name == "legal-rag-test"

    assert settings.expected_major_version == 9

    assert settings.request_timeout_seconds == 10

    assert settings.max_retries == 2


def test_invalid_url_scheme_is_rejected() -> None:
    with pytest.raises(
        ValidationError,
        match="http 或 https",
    ):
        ElasticsearchSettings(
            url="ftp://127.0.0.1:9200",
        )


def test_missing_hostname_is_rejected() -> None:
    with pytest.raises(
        ValidationError,
        match="缺少主机名",
    ):
        ElasticsearchSettings(
            url="http://",
        )


def test_credentials_in_url_are_rejected() -> None:
    with pytest.raises(
        ValidationError,
        match="不要在.*URL",
    ):
        ElasticsearchSettings(
            url=("http://elastic:secret@127.0.0.1:9200"),
        )


def test_timeout_must_be_positive() -> None:
    with pytest.raises(
        ValidationError,
        match="必须大于 0",
    ):
        ElasticsearchSettings(
            request_timeout_seconds=0,
        )


def test_major_version_must_be_positive() -> None:
    with pytest.raises(
        ValidationError,
        match="主版本必须大于 0",
    ):
        ElasticsearchSettings(
            expected_major_version=0,
        )


def test_max_retries_cannot_be_negative() -> None:
    with pytest.raises(
        ValidationError,
        match="不能小于 0",
    ):
        ElasticsearchSettings(
            max_retries=-1,
        )


def test_username_requires_password() -> None:
    with pytest.raises(
        ValidationError,
        match="必须同时配置",
    ):
        ElasticsearchSettings(
            username="elastic",
        )


def test_password_requires_username() -> None:
    with pytest.raises(
        ValidationError,
        match="必须同时配置",
    ):
        ElasticsearchSettings(
            password="secret",
        )


def test_basic_auth_and_api_key_conflict() -> None:
    with pytest.raises(
        ValidationError,
        match="不能同时配置",
    ):
        ElasticsearchSettings(
            username="elastic",
            password="secret",
            api_key="test-api-key",
        )


def test_blank_secret_is_rejected() -> None:
    with pytest.raises(
        ValidationError,
        match="不能为空字符串",
    ):
        ElasticsearchSettings(
            api_key="   ",
        )
