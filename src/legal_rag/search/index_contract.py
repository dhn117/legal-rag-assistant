from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ElasticsearchIndexContractError(ValueError):
    """索引契约不符合项目约束。"""


@dataclass(
    frozen=True,
    slots=True,
)
class EmbeddingArtifactContract:
    """从离线向量产物读取的索引约束。"""

    dimension: int
    dtype: str
    normalize_embeddings: bool
    total_vector_count: int
    model_manifest_sha256: str
    partitions: tuple[str, ...]


def _require_integer(
    value: object,
    field_name: str,
) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ElasticsearchIndexContractError(f"{field_name} 必须是整数")

    return value


def _require_string(
    value: object,
    field_name: str,
) -> str:
    if not isinstance(value, str):
        raise ElasticsearchIndexContractError(f"{field_name} 必须是字符串")

    normalized = value.strip()

    if not normalized:
        raise ElasticsearchIndexContractError(f"{field_name} 不能为空")

    return normalized


def load_embedding_artifact_contract(
    inventory_path: Path,
) -> EmbeddingArtifactContract:
    """读取并验证阶段 5B 的向量清单。"""

    if not inventory_path.is_file():
        raise ElasticsearchIndexContractError(f"向量产物清单不存在：{inventory_path}")

    try:
        payload = json.loads(inventory_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ElasticsearchIndexContractError("向量产物清单不是有效 JSON") from exc

    if not isinstance(payload, dict):
        raise ElasticsearchIndexContractError("向量产物清单必须是 JSON 对象")

    dimension = _require_integer(
        payload.get("dimension"),
        "dimension",
    )

    if dimension <= 0:
        raise ElasticsearchIndexContractError("dimension 必须大于 0")

    if dimension > 4096:
        raise ElasticsearchIndexContractError("dimension 超过 Elasticsearch dense_vector 上限 4096")

    dtype = _require_string(
        payload.get("dtype"),
        "dtype",
    )

    if dtype != "float32":
        raise ElasticsearchIndexContractError("当前索引契约只接受 float32 向量")

    normalize_embeddings = payload.get("normalize_embeddings")

    if normalize_embeddings is not True:
        raise ElasticsearchIndexContractError("dot_product 检索要求当前向量已经归一化")

    total_vector_count = _require_integer(
        payload.get("total_vector_count"),
        "total_vector_count",
    )

    if total_vector_count <= 0:
        raise ElasticsearchIndexContractError("total_vector_count 必须大于 0")

    model_manifest_sha256 = _require_string(
        payload.get("model_manifest_sha256"),
        "model_manifest_sha256",
    )

    if len(model_manifest_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in model_manifest_sha256.lower()
    ):
        raise ElasticsearchIndexContractError("model_manifest_sha256 不是有效 SHA-256")

    partitions_payload = payload.get("partitions")

    if not isinstance(
        partitions_payload,
        dict,
    ):
        raise ElasticsearchIndexContractError("partitions 必须是 JSON 对象")

    expected_partitions = {
        "current_core",
        "current_supplemental",
    }

    available_partitions = set(partitions_payload)

    missing_partitions = expected_partitions - available_partitions

    if missing_partitions:
        raise ElasticsearchIndexContractError(
            "向量清单缺少分区：" + ", ".join(sorted(missing_partitions))
        )

    partition_total = 0

    for partition_name in expected_partitions:
        partition_payload = partitions_payload[partition_name]

        if not isinstance(
            partition_payload,
            dict,
        ):
            raise ElasticsearchIndexContractError(f"{partition_name} 必须是 JSON 对象")

        record_count = _require_integer(
            partition_payload.get("record_count"),
            (f"{partition_name}.record_count"),
        )

        if record_count <= 0:
            raise ElasticsearchIndexContractError(f"{partition_name} 记录数必须大于 0")

        partition_dimension = _require_integer(
            partition_payload.get("dimension"),
            (f"{partition_name}.dimension"),
        )

        if partition_dimension != dimension:
            raise ElasticsearchIndexContractError(f"{partition_name} 向量维度不一致")

        partition_dtype = _require_string(
            partition_payload.get("dtype"),
            (f"{partition_name}.dtype"),
        )

        if partition_dtype != dtype:
            raise ElasticsearchIndexContractError(f"{partition_name} 向量类型不一致")

        if partition_payload.get("validation_passed") is not True:
            raise ElasticsearchIndexContractError(f"{partition_name} 完整性验证未通过")

        partition_total += record_count

    if partition_total != total_vector_count:
        raise ElasticsearchIndexContractError("分区记录数之和与total_vector_count 不一致")

    return EmbeddingArtifactContract(
        dimension=dimension,
        dtype=dtype,
        normalize_embeddings=True,
        total_vector_count=(total_vector_count),
        model_manifest_sha256=(model_manifest_sha256.lower()),
        partitions=tuple(sorted(expected_partitions)),
    )


def validate_index_name(
    name: str,
    field_name: str,
) -> str:
    """校验 Elasticsearch 索引或别名名称。"""

    if name != name.strip():
        raise ElasticsearchIndexContractError(f"{field_name} 前后不能有空格")

    if not name:
        raise ElasticsearchIndexContractError(f"{field_name} 不能为空")

    if name != name.lower():
        raise ElasticsearchIndexContractError(f"{field_name} 必须使用小写")

    if name[0] in {
        "_",
        "-",
        "+",
    }:
        raise ElasticsearchIndexContractError(f"{field_name} 不能以 _、- 或 + 开头")

    if name in {
        ".",
        "..",
    }:
        raise ElasticsearchIndexContractError(f"{field_name} 不能是 . 或 ..")

    forbidden = set('\\/*?"<>| ,#:')

    if any(character in forbidden for character in name):
        raise ElasticsearchIndexContractError(f"{field_name} 包含非法字符")

    if len(name.encode("utf-8")) > 255:
        raise ElasticsearchIndexContractError(f"{field_name} 超过 255 字节")

    return name


def _text_with_raw(
    *,
    ignore_above: int = 512,
) -> dict[str, Any]:
    return {
        "type": "text",
        "analyzer": "legal_smartcn",
        "search_analyzer": ("legal_smartcn"),
        "fields": {
            "raw": {
                "type": "keyword",
                "ignore_above": (ignore_above),
            }
        },
    }


def build_legal_index_definition(
    *,
    embedding: EmbeddingArtifactContract,
    physical_index: str,
    read_alias: str,
    write_alias: str,
    core_read_alias: str,
    supplemental_read_alias: str,
) -> dict[str, Any]:
    """构造现行国家法律混合检索索引。"""

    names = {
        "physical_index": (physical_index),
        "read_alias": read_alias,
        "write_alias": write_alias,
        "core_read_alias": (core_read_alias),
        "supplemental_read_alias": (supplemental_read_alias),
    }

    validated_names = {
        field_name: validate_index_name(
            value,
            field_name,
        )
        for field_name, value in names.items()
    }

    if len(set(validated_names.values())) != len(validated_names):
        raise ElasticsearchIndexContractError("物理索引名称和别名必须互不相同")

    date_mapping = {
        "type": "date",
        "format": ("strict_date_optional_time||yyyy-MM-dd"),
    }

    properties: dict[str, Any] = {
        "chunk_id": {
            "type": "keyword",
        },
        "document_id": {
            "type": "keyword",
        },
        "source_record_id": {
            "type": "keyword",
        },
        "row_index": {
            "type": "integer",
        },
        "chunk_index": {
            "type": "integer",
        },
        "dataset_partition": {
            "type": "keyword",
        },
        "jurisdiction_level": {
            "type": "keyword",
        },
        "region_name": {
            "type": "keyword",
        },
        "law_type": {
            "type": "keyword",
        },
        "status": {
            "type": "keyword",
        },
        "raw_status": {
            "type": "keyword",
        },
        "document_form": {
            "type": "keyword",
        },
        "chunk_type": {
            "type": "keyword",
        },
        "parser_route": {
            "type": "keyword",
        },
        "version_group_id": {
            "type": "keyword",
        },
        "is_latest": {
            "type": "boolean",
        },
        "title": _text_with_raw(),
        "canonical_title": (_text_with_raw()),
        "office": _text_with_raw(),
        "chapter_title": (_text_with_raw()),
        "section_title": (_text_with_raw()),
        "article_heading": (_text_with_raw()),
        "article_number": {
            "type": "keyword",
        },
        "article_order": {
            "type": "integer",
        },
        "publish_date": date_mapping,
        "effective_date_candidate": (date_mapping),
        "indexed_at_utc": date_mapping,
        "expiry_field_interpretation": {
            "type": "keyword",
        },
        "content": {
            "type": "text",
            "analyzer": ("legal_smartcn"),
            "search_analyzer": ("legal_smartcn"),
        },
        "retrieval_text": {
            "type": "text",
            "analyzer": ("legal_smartcn"),
            "search_analyzer": ("legal_smartcn"),
        },
        "embedding": {
            "type": "dense_vector",
            "element_type": "float",
            "dims": embedding.dimension,
            "index": True,
            "similarity": "dot_product",
            "index_options": {
                "type": "int8_hnsw",
                "m": 16,
                "ef_construction": 100,
            },
        },
        "content_hash": {
            "type": "keyword",
        },
        "retrieval_text_hash": {
            "type": "keyword",
        },
        "source_url": {
            "type": "keyword",
            "index": False,
            "doc_values": False,
        },
        "metadata": {
            "type": "flattened",
        },
    }

    return {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "refresh_interval": "30s",
            "analysis": {
                "analyzer": {
                    "legal_smartcn": {
                        "type": "custom",
                        "tokenizer": ("smartcn_tokenizer"),
                        "filter": [
                            "lowercase",
                        ],
                    }
                }
            },
        },
        "mappings": {
            "dynamic": "strict",
            "_source": {
                "enabled": True,
            },
            "_meta": {
                "schema_version": "1.0",
                "embedding_dimension": (embedding.dimension),
                "embedding_dtype": (embedding.dtype),
                "normalize_embeddings": (embedding.normalize_embeddings),
                "model_manifest_sha256": (embedding.model_manifest_sha256),
                "expected_document_count": (embedding.total_vector_count),
            },
            "properties": properties,
        },
        "aliases": {
            read_alias: {},
            write_alias: {
                "is_write_index": True,
            },
            core_read_alias: {"filter": {"term": {"dataset_partition": ("current_core")}}},
            supplemental_read_alias: {
                "filter": {"term": {"dataset_partition": ("current_supplemental")}}
            },
        },
    }
