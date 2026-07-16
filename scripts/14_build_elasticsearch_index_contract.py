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
from legal_rag.search.config import (
    ElasticsearchSettings,
)
from legal_rag.search.index_contract import (
    build_legal_index_definition,
    load_embedding_artifact_contract,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=("离线生成 Elasticsearch 法律混合检索索引契约"))

    parser.add_argument(
        "--inventory",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "embedding_artifact_inventory.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "elasticsearch_index_contract.json"),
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


def sha256_json(
    payload: dict[str, Any],
) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def main() -> None:
    args = parse_args()

    inventory_path = args.inventory.resolve()

    output_path = args.output.resolve()

    settings = ElasticsearchSettings()

    embedding = load_embedding_artifact_contract(inventory_path)

    definition = build_legal_index_definition(
        embedding=embedding,
        physical_index=(settings.current_index),
        read_alias=(settings.read_alias),
        write_alias=(settings.write_alias),
        core_read_alias=(settings.core_read_alias),
        supplemental_read_alias=(settings.supplemental_read_alias),
    )

    embedding_mapping = definition["mappings"]["properties"]["embedding"]

    aliases = definition["aliases"]

    checks = {
        "inventory_exists": (inventory_path.is_file()),
        "dimension_positive": (embedding.dimension > 0),
        "dtype_float32": (embedding.dtype == "float32"),
        "normalized_embeddings": (embedding.normalize_embeddings is True),
        "vector_count_valid": (embedding.total_vector_count == 53574),
        "dynamic_strict": (definition["mappings"]["dynamic"] == "strict"),
        "smartcn_analyzer_defined": (
            "legal_smartcn" in definition["settings"]["analysis"]["analyzer"]
        ),
        "dense_vector_type": (embedding_mapping["type"] == "dense_vector"),
        "dense_vector_dimension": (embedding_mapping["dims"] == embedding.dimension),
        "dense_vector_indexed": (embedding_mapping["index"] is True),
        "dense_vector_similarity": (embedding_mapping["similarity"] == "dot_product"),
        "dense_vector_index_type": (embedding_mapping["index_options"]["type"] == "int8_hnsw"),
        "read_alias_defined": (settings.read_alias in aliases),
        "write_alias_defined": (settings.write_alias in aliases),
        "write_alias_marked": (aliases[settings.write_alias]["is_write_index"] is True),
        "core_alias_defined": (settings.core_read_alias in aliases),
        "supplemental_alias_defined": (settings.supplemental_read_alias in aliases),
    }

    passed = all(checks.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": (datetime.now(UTC).isoformat()),
        "mode": "offline_contract_only",
        "cluster_modified": False,
        "inventory_path": str(inventory_path),
        "inventory_sha256": (sha256_file(inventory_path)),
        "physical_index": (settings.current_index),
        "aliases": {
            "read": (settings.read_alias),
            "write": (settings.write_alias),
            "core_read": (settings.core_read_alias),
            "supplemental_read": (settings.supplemental_read_alias),
        },
        "embedding_contract": {
            "dimension": (embedding.dimension),
            "dtype": embedding.dtype,
            "normalize_embeddings": (embedding.normalize_embeddings),
            "total_vector_count": (embedding.total_vector_count),
            "model_manifest_sha256": (embedding.model_manifest_sha256),
            "partitions": list(embedding.partitions),
        },
        "index_definition_sha256": (sha256_json(definition)),
        "checks": checks,
        "passed": passed,
        "index_definition": definition,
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

    print("\n===== Elasticsearch 索引契约检查 =====")

    print(
        "physical_index:",
        settings.current_index,
    )

    print(
        "embedding_dimension:",
        embedding.dimension,
    )

    print(
        "embedding_dtype:",
        embedding.dtype,
    )

    print(
        "normalize_embeddings:",
        embedding.normalize_embeddings,
    )

    print(
        "total_vector_count:",
        embedding.total_vector_count,
    )

    print(
        "index_definition_sha256:",
        report["index_definition_sha256"],
    )

    for name, value in checks.items():
        print(f"{name}: {value}")

    print("passed:", passed)

    print(
        "\n报告文件：",
        output_path,
        sep="",
    )

    if not passed:
        raise SystemExit("\nFAIL：Elasticsearch 索引契约检查失败。")

    print("\nPASS：Elasticsearch 法律索引契约验证通过；尚未修改集群。")


if __name__ == "__main__":
    main()
