from __future__ import annotations

from typing import Any

from elasticsearch import Elasticsearch

from legal_rag.search.config import (
    ElasticsearchSettings,
)


def build_elasticsearch_client(
    settings: ElasticsearchSettings | None = None,
) -> Elasticsearch:
    """创建 Elasticsearch 官方同步客户端。

    创建客户端本身不会建立索引，
    不会写入或删除任何集群数据。
    """

    resolved = settings if settings is not None else ElasticsearchSettings()

    client_options: dict[str, Any] = {
        "request_timeout": (resolved.request_timeout_seconds),
        "max_retries": resolved.max_retries,
        "retry_on_timeout": True,
    }

    if resolved.url.startswith("https://"):
        client_options["verify_certs"] = resolved.verify_certs

    if resolved.api_key is not None:
        client_options["api_key"] = resolved.api_key.get_secret_value()

    elif resolved.username is not None and resolved.password is not None:
        client_options["basic_auth"] = (
            resolved.username,
            resolved.password.get_secret_value(),
        )

    return Elasticsearch(
        resolved.url,
        **client_options,
    )
