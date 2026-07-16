from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from elasticsearch import Elasticsearch

from legal_rag.search.index_contract import (
    ElasticsearchIndexContractError,
    validate_index_name,
)


class ElasticsearchIndexAdminError(RuntimeError):
    """Elasticsearch 索引创建或在线校验失败。"""


@dataclass(
    frozen=True,
    slots=True,
)
class LegalIndexContract:
    """已经固化的 Elasticsearch 法律索引契约。"""

    physical_index: str

    read_alias: str

    write_alias: str

    core_read_alias: str

    supplemental_read_alias: str

    embedding_dimension: int

    expected_document_count: int

    definition_sha256: str

    definition: dict[str, Any]

    @property
    def alias_names(
        self,
    ) -> tuple[str, ...]:
        """返回当前契约中的全部别名。"""

        return (
            self.read_alias,
            self.write_alias,
            self.core_read_alias,
            self.supplemental_read_alias,
        )


def response_body(
    response: Any,
) -> dict[str, Any]:
    """提取 Elasticsearch API 的 JSON 对象响应体。"""

    payload = getattr(
        response,
        "body",
        response,
    )

    if not isinstance(
        payload,
        dict,
    ):
        raise ElasticsearchIndexAdminError("Elasticsearch 响应体不是 JSON 对象")

    return cast(
        dict[str, Any],
        payload,
    )


def sha256_json(
    payload: dict[str, Any],
) -> str:
    """计算规范化 JSON 的 SHA-256。"""

    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def _require_dict(
    value: object,
    field_name: str,
) -> dict[str, Any]:
    if not isinstance(
        value,
        dict,
    ):
        raise ElasticsearchIndexContractError(f"{field_name} 必须是 JSON 对象")

    return cast(
        dict[str, Any],
        value,
    )


def _require_string(
    value: object,
    field_name: str,
) -> str:
    if not isinstance(
        value,
        str,
    ):
        raise ElasticsearchIndexContractError(f"{field_name} 必须是字符串")

    normalized = value.strip()

    if not normalized:
        raise ElasticsearchIndexContractError(f"{field_name} 不能为空")

    return normalized


def _require_integer(
    value: object,
    field_name: str,
) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ElasticsearchIndexContractError(f"{field_name} 必须是整数")

    return value


def load_legal_index_contract(
    report_path: Path,
) -> LegalIndexContract:
    """读取并校验阶段 6B-1 的索引契约报告。"""

    if not report_path.is_file():
        raise ElasticsearchIndexContractError(f"索引契约报告不存在：{report_path}")

    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))

    except json.JSONDecodeError as exc:
        raise ElasticsearchIndexContractError("索引契约报告不是有效 JSON") from exc

    report = _require_dict(
        payload,
        "contract_report",
    )

    if report.get("passed") is not True:
        raise ElasticsearchIndexContractError("索引契约报告未通过验收")

    if report.get("cluster_modified") is not False:
        raise ElasticsearchIndexContractError("索引契约报告不是离线生成结果")

    physical_index = validate_index_name(
        _require_string(
            report.get("physical_index"),
            "physical_index",
        ),
        "physical_index",
    )

    alias_payload = _require_dict(
        report.get("aliases"),
        "aliases",
    )

    read_alias = validate_index_name(
        _require_string(
            alias_payload.get("read"),
            "aliases.read",
        ),
        "read_alias",
    )

    write_alias = validate_index_name(
        _require_string(
            alias_payload.get("write"),
            "aliases.write",
        ),
        "write_alias",
    )

    core_read_alias = validate_index_name(
        _require_string(
            alias_payload.get("core_read"),
            "aliases.core_read",
        ),
        "core_read_alias",
    )

    supplemental_read_alias = validate_index_name(
        _require_string(
            alias_payload.get("supplemental_read"),
            ("aliases.supplemental_read"),
        ),
        "supplemental_read_alias",
    )

    all_names = (
        physical_index,
        read_alias,
        write_alias,
        core_read_alias,
        supplemental_read_alias,
    )

    if len(all_names) != len(set(all_names)):
        raise ElasticsearchIndexContractError("物理索引名称和各别名必须互不相同")

    definition = _require_dict(
        report.get("index_definition"),
        "index_definition",
    )

    expected_definition_sha256 = _require_string(
        report.get("index_definition_sha256"),
        "index_definition_sha256",
    ).lower()

    actual_definition_sha256 = sha256_json(definition)

    if actual_definition_sha256 != expected_definition_sha256:
        raise ElasticsearchIndexContractError("索引定义 SHA-256 与报告不一致")

    mappings = _require_dict(
        definition.get("mappings"),
        "index_definition.mappings",
    )

    properties = _require_dict(
        mappings.get("properties"),
        ("index_definition.mappings.properties"),
    )

    embedding_mapping = _require_dict(
        properties.get("embedding"),
        "embedding mapping",
    )

    embedding_dimension = _require_integer(
        embedding_mapping.get("dims"),
        "embedding.dims",
    )

    mapping_meta = _require_dict(
        mappings.get("_meta"),
        "index_definition.mappings._meta",
    )

    expected_document_count = _require_integer(
        mapping_meta.get("expected_document_count"),
        ("mappings._meta.expected_document_count"),
    )

    if embedding_dimension <= 0:
        raise ElasticsearchIndexContractError("embedding.dims 必须大于 0")

    if expected_document_count <= 0:
        raise ElasticsearchIndexContractError("expected_document_count 必须大于 0")

    definition_aliases = _require_dict(
        definition.get("aliases"),
        "index_definition.aliases",
    )

    expected_aliases = {
        read_alias,
        write_alias,
        core_read_alias,
        supplemental_read_alias,
    }

    if set(definition_aliases) != expected_aliases:
        raise ElasticsearchIndexContractError("索引定义中的别名与报告不一致")

    return LegalIndexContract(
        physical_index=physical_index,
        read_alias=read_alias,
        write_alias=write_alias,
        core_read_alias=core_read_alias,
        supplemental_read_alias=(supplemental_read_alias),
        embedding_dimension=(embedding_dimension),
        expected_document_count=(expected_document_count),
        definition_sha256=(actual_definition_sha256),
        definition=definition,
    )


def create_index_if_absent(
    client: Elasticsearch,
    contract: LegalIndexContract,
) -> bool:
    """创建物理索引。

    索引已经存在时不做修改并返回 False。
    """

    index_exists = bool(client.indices.exists(index=contract.physical_index))

    if index_exists:
        return False

    conflicting_aliases = [
        alias_name
        for alias_name in contract.alias_names
        if bool(client.indices.exists_alias(name=alias_name))
    ]

    if conflicting_aliases:
        raise ElasticsearchIndexAdminError(
            "目标物理索引尚不存在，但以下别名已经存在：" + ", ".join(conflicting_aliases)
        )

    settings = _require_dict(
        contract.definition.get("settings"),
        "contract.definition.settings",
    )

    mappings = _require_dict(
        contract.definition.get("mappings"),
        "contract.definition.mappings",
    )

    aliases = _require_dict(
        contract.definition.get("aliases"),
        "contract.definition.aliases",
    )

    response = response_body(
        client.indices.create(
            index=contract.physical_index,
            settings=settings,
            mappings=mappings,
            aliases=aliases,
        )
    )

    if response.get("acknowledged") is not True:
        raise ElasticsearchIndexAdminError("Elasticsearch 未确认索引创建请求")

    if (
        str(
            response.get(
                "index",
                "",
            )
        )
        != contract.physical_index
    ):
        raise ElasticsearchIndexAdminError("Elasticsearch 返回的索引名称不一致")

    return True


def collect_analyze_tokens(
    analyze_response: dict[str, Any],
) -> list[str]:
    """提取 Analyze API 返回的词元。"""

    token_rows = analyze_response.get(
        "tokens",
        [],
    )

    if not isinstance(
        token_rows,
        list,
    ):
        return []

    tokens: list[str] = []

    for row in token_rows:
        if not isinstance(
            row,
            dict,
        ):
            continue

        token = str(
            row.get(
                "token",
                "",
            )
        ).strip()

        if token:
            tokens.append(token)

    return tokens


def _term_filter_value(
    alias_config: dict[str, Any],
    field_name: str,
) -> str | None:
    """读取过滤别名中的 term 条件值。"""

    filter_payload = alias_config.get("filter")

    if not isinstance(
        filter_payload,
        dict,
    ):
        return None

    term_payload = filter_payload.get("term")

    if not isinstance(
        term_payload,
        dict,
    ):
        return None

    value = term_payload.get(field_name)

    if isinstance(value, str):
        return value

    if isinstance(value, dict):
        nested_value = value.get("value")

        if isinstance(
            nested_value,
            str,
        ):
            return nested_value

    return None


def validate_live_index_state(
    *,
    contract: LegalIndexContract,
    mapping_response: dict[str, Any],
    settings_response: dict[str, Any],
    alias_response: dict[str, Any],
    analyze_response: dict[str, Any],
    count_response: dict[str, Any],
    health_response: dict[str, Any],
) -> dict[str, bool]:
    """验证在线索引是否符合离线契约。"""

    index_name = contract.physical_index

    mapping_root = _require_dict(
        mapping_response.get(index_name),
        f"mapping_response.{index_name}",
    )

    mappings = _require_dict(
        mapping_root.get("mappings"),
        "live mappings",
    )

    properties = _require_dict(
        mappings.get("properties"),
        "live mappings.properties",
    )

    embedding_mapping = _require_dict(
        properties.get("embedding"),
        "live embedding mapping",
    )

    index_options = _require_dict(
        embedding_mapping.get("index_options"),
        ("live embedding.index_options"),
    )

    mapping_meta = _require_dict(
        mappings.get("_meta"),
        "live mappings._meta",
    )

    settings_root = _require_dict(
        settings_response.get(index_name),
        f"settings_response.{index_name}",
    )

    settings_payload = _require_dict(
        settings_root.get("settings"),
        "live settings",
    )

    index_settings = _require_dict(
        settings_payload.get("index"),
        "live settings.index",
    )

    analysis = _require_dict(
        index_settings.get("analysis"),
        "live settings.index.analysis",
    )

    analyzers = _require_dict(
        analysis.get("analyzer"),
        "live analyzers",
    )

    alias_root = _require_dict(
        alias_response.get(index_name),
        f"alias_response.{index_name}",
    )

    aliases = _require_dict(
        alias_root.get("aliases"),
        "live aliases",
    )

    expected_aliases = _require_dict(
        contract.definition.get("aliases"),
        "contract aliases",
    )

    smartcn_tokens = collect_analyze_tokens(analyze_response)

    count_value = count_response.get("count")

    current_document_count = (
        count_value
        if (
            isinstance(
                count_value,
                int,
            )
            and not isinstance(
                count_value,
                bool,
            )
        )
        else -1
    )

    health_status = str(
        health_response.get(
            "status",
            "",
        )
    )

    source_payload = mappings.get("_source")

    source_enabled = (
        True
        if source_payload is None
        else (
            isinstance(
                source_payload,
                dict,
            )
            and source_payload.get(
                "enabled",
                True,
            )
            is True
        )
    )

    write_alias_config = _require_dict(
        aliases.get(contract.write_alias),
        "live write alias",
    )

    core_alias_config = _require_dict(
        aliases.get(contract.core_read_alias),
        "live core alias",
    )

    supplemental_alias_config = _require_dict(
        aliases.get(contract.supplemental_read_alias),
        "live supplemental alias",
    )

    return {
        "physical_index_exists": True,
        "mapping_dynamic_strict": (mappings.get("dynamic") == "strict"),
        "source_enabled": (source_enabled),
        "embedding_type_dense_vector": (embedding_mapping.get("type") == "dense_vector"),
        "embedding_dimension_matches": (
            embedding_mapping.get("dims") == contract.embedding_dimension
        ),
        "embedding_similarity_dot_product": (embedding_mapping.get("similarity") == "dot_product"),
        "embedding_index_enabled": (
            embedding_mapping.get(
                "index",
                True,
            )
            is True
        ),
        "embedding_index_type_int8_hnsw": (index_options.get("type") == "int8_hnsw"),
        "embedding_hnsw_m_16": (str(index_options.get("m")) == "16"),
        "embedding_ef_construction_100": (str(index_options.get("ef_construction")) == "100"),
        "mapping_meta_dimension_matches": (
            mapping_meta.get("embedding_dimension") == contract.embedding_dimension
        ),
        "mapping_meta_count_matches": (
            mapping_meta.get("expected_document_count") == contract.expected_document_count
        ),
        "one_primary_shard": (str(index_settings.get("number_of_shards")) == "1"),
        "zero_replicas": (str(index_settings.get("number_of_replicas")) == "0"),
        "refresh_interval_30s": (str(index_settings.get("refresh_interval")) == "30s"),
        "legal_smartcn_analyzer_present": ("legal_smartcn" in analyzers),
        "smartcn_analyze_returns_tokens": (len(smartcn_tokens) >= 2),
        "aliases_exact": (set(aliases) == set(expected_aliases)),
        "write_alias_is_write_index": (write_alias_config.get("is_write_index") is True),
        "core_alias_filter_matches": (
            _term_filter_value(
                core_alias_config,
                "dataset_partition",
            )
            == "current_core"
        ),
        "supplemental_alias_filter_matches": (
            _term_filter_value(
                supplemental_alias_config,
                "dataset_partition",
            )
            == "current_supplemental"
        ),
        "index_is_empty": (current_document_count == 0),
        "index_health_not_red": (
            health_status
            in {
                "green",
                "yellow",
            }
        ),
        "health_not_timed_out": (health_response.get("timed_out") is False),
    }
