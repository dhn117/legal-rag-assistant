from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from legal_rag.core.config import (
    PROJECT_ROOT,
)
from legal_rag.search.client import (
    build_elasticsearch_client,
)
from legal_rag.search.config import (
    ElasticsearchSettings,
)
from legal_rag.search.index_admin import (
    collect_analyze_tokens,
    create_index_if_absent,
    load_legal_index_contract,
    response_body,
    sha256_json,
    validate_live_index_state,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("创建或验证 Elasticsearch 现行国家法律混合检索索引")
    )

    parser.add_argument(
        "--contract",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "elasticsearch_index_contract.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / ("elasticsearch_index_creation_report.json")),
    )

    return parser.parse_args()


def sha256_file(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def main() -> None:
    args = parse_args()

    contract_path = args.contract.resolve()

    output_path = args.output.resolve()

    settings = ElasticsearchSettings()

    contract = load_legal_index_contract(contract_path)

    configured_names = {
        "physical_index": (settings.current_index),
        "read_alias": (settings.read_alias),
        "write_alias": (settings.write_alias),
        "core_read_alias": (settings.core_read_alias),
        "supplemental_read_alias": (settings.supplemental_read_alias),
    }

    contract_names = {
        "physical_index": (contract.physical_index),
        "read_alias": (contract.read_alias),
        "write_alias": (contract.write_alias),
        "core_read_alias": (contract.core_read_alias),
        "supplemental_read_alias": (contract.supplemental_read_alias),
    }

    if configured_names != contract_names:
        raise SystemExit("FAIL：.env 中的索引名称与离线索引契约不一致。")

    client = build_elasticsearch_client(settings)

    try:
        if client.ping() is not True:
            raise SystemExit("FAIL：无法连接 Elasticsearch。")

        cluster_info = response_body(client.info())

        if (
            str(
                cluster_info.get(
                    "cluster_name",
                    "",
                )
            )
            != settings.cluster_name
        ):
            raise SystemExit("FAIL：Elasticsearch 集群名称不匹配。")

        created_now = create_index_if_absent(
            client,
            contract,
        )

        mapping_response = response_body(
            client.indices.get_mapping(index=(contract.physical_index))
        )

        settings_response = response_body(
            client.indices.get_settings(index=(contract.physical_index))
        )

        alias_response = response_body(client.indices.get_alias(index=(contract.physical_index)))

        analyze_response = response_body(
            client.indices.analyze(
                index=(contract.physical_index),
                analyzer="legal_smartcn",
                text=("中华人民共和国劳动合同法规定试用期不得随意延长"),
            )
        )

        count_response = response_body(client.count(index=contract.read_alias))

        health_response = response_body(
            client.cluster.health(
                index=(contract.physical_index),
                wait_for_status="yellow",
                timeout="10s",
            )
        )

    finally:
        client.close()

    checks = validate_live_index_state(
        contract=contract,
        mapping_response=(mapping_response),
        settings_response=(settings_response),
        alias_response=(alias_response),
        analyze_response=(analyze_response),
        count_response=(count_response),
        health_response=(health_response),
    )

    passed = all(checks.values())

    smartcn_tokens = collect_analyze_tokens(analyze_response)

    count_value = count_response.get(
        "count",
        -1,
    )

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

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": (datetime.now(UTC).isoformat()),
        "contract_path": str(contract_path),
        "contract_file_sha256": (sha256_file(contract_path)),
        "index_definition_sha256": (contract.definition_sha256),
        "cluster_name": str(
            cluster_info.get(
                "cluster_name",
                "",
            )
        ),
        "node_name": str(
            cluster_info.get(
                "name",
                "",
            )
        ),
        "physical_index": (contract.physical_index),
        "created_now": created_now,
        "cluster_modified": (created_now),
        "aliases": {
            "read": (contract.read_alias),
            "write": (contract.write_alias),
            "core_read": (contract.core_read_alias),
            "supplemental_read": (contract.supplemental_read_alias),
        },
        "embedding_dimension": (contract.embedding_dimension),
        "expected_document_count": (contract.expected_document_count),
        "current_document_count": (current_document_count),
        "health_status": str(
            health_response.get(
                "status",
                "",
            )
        ),
        "smartcn_tokens": (smartcn_tokens),
        "smartcn_token_count": len(smartcn_tokens),
        "live_mapping_sha256": (sha256_json(mapping_response)),
        "live_settings_sha256": (sha256_json(settings_response)),
        "live_aliases_sha256": (sha256_json(alias_response)),
        "checks": checks,
        "passed": passed,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== Elasticsearch 法律索引创建与验收 =====")

    print(
        "cluster_name:",
        report["cluster_name"],
    )

    print(
        "node_name:",
        report["node_name"],
    )

    print(
        "physical_index:",
        contract.physical_index,
    )

    print(
        "created_now:",
        created_now,
    )

    print(
        "embedding_dimension:",
        contract.embedding_dimension,
    )

    print(
        "expected_document_count:",
        contract.expected_document_count,
    )

    print(
        "current_document_count:",
        current_document_count,
    )

    print(
        "health_status:",
        report["health_status"],
    )

    print(
        "smartcn_tokens:",
        smartcn_tokens,
    )

    for name, value in checks.items():
        print(f"{name}: {value}")

    print("passed:", passed)

    print(f"\n报告文件：{output_path}")

    if not passed:
        raise SystemExit("\nFAIL：Elasticsearch 法律索引创建后验收失败。")

    print(
        "\nPASS：Elasticsearch 法律索引、HNSW Mapping、SmartCN 和四个别名均验证通过；当前索引为空。"
    )


if __name__ == "__main__":
    main()
