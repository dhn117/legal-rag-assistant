from elasticsearch import Elasticsearch

from legal_rag.search.client import (
    build_elasticsearch_client,
)
from legal_rag.search.config import (
    ElasticsearchSettings,
)


def test_build_http_elasticsearch_client() -> None:
    settings = ElasticsearchSettings(
        url="http://127.0.0.1:9200",
        cluster_name="legal-rag-test",
        request_timeout_seconds=5,
        max_retries=1,
    )

    client = build_elasticsearch_client(settings)

    try:
        assert isinstance(
            client,
            Elasticsearch,
        )

    finally:
        client.close()


def test_build_basic_auth_client() -> None:
    settings = ElasticsearchSettings(
        url="https://127.0.0.1:9200",
        cluster_name="legal-rag-test",
        username="elastic",
        password="secret",
        verify_certs=True,
    )

    client = build_elasticsearch_client(settings)

    try:
        assert isinstance(
            client,
            Elasticsearch,
        )

    finally:
        client.close()


def test_build_api_key_client() -> None:
    settings = ElasticsearchSettings(
        url="https://127.0.0.1:9200",
        cluster_name="legal-rag-test",
        api_key="test-api-key",
        verify_certs=True,
    )

    client = build_elasticsearch_client(settings)

    try:
        assert isinstance(
            client,
            Elasticsearch,
        )

    finally:
        client.close()
