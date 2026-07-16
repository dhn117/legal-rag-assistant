import json
from pathlib import Path

import pytest

from legal_rag.search.index_contract import (
    ElasticsearchIndexContractError,
    build_legal_index_definition,
    load_embedding_artifact_contract,
    validate_index_name,
)


def write_inventory(
    path: Path,
    *,
    normalized: bool = True,
) -> None:
    payload = {
        "total_vector_count": 53574,
        "dimension": 1024,
        "dtype": "float32",
        "model_manifest_sha256": ("a" * 64),
        "normalize_embeddings": (normalized),
        "partitions": {
            "current_core": {
                "record_count": 53053,
                "dimension": 1024,
                "dtype": "float32",
                "validation_passed": True,
            },
            "current_supplemental": {
                "record_count": 521,
                "dimension": 1024,
                "dtype": "float32",
                "validation_passed": True,
            },
        },
    }

    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


def test_load_embedding_contract(
    tmp_path: Path,
) -> None:
    inventory_path = tmp_path / "inventory.json"

    write_inventory(inventory_path)

    contract = load_embedding_artifact_contract(inventory_path)

    assert contract.dimension == 1024
    assert contract.dtype == "float32"

    assert contract.total_vector_count == 53574

    assert contract.normalize_embeddings is True


def test_reject_non_normalized_vectors(
    tmp_path: Path,
) -> None:
    inventory_path = tmp_path / "inventory.json"

    write_inventory(
        inventory_path,
        normalized=False,
    )

    with pytest.raises(
        ElasticsearchIndexContractError,
        match="已经归一化",
    ):
        load_embedding_artifact_contract(inventory_path)


def test_build_index_definition(
    tmp_path: Path,
) -> None:
    inventory_path = tmp_path / "inventory.json"

    write_inventory(inventory_path)

    embedding = load_embedding_artifact_contract(inventory_path)

    definition = build_legal_index_definition(
        embedding=embedding,
        physical_index=("legal-current-v1-000001"),
        read_alias=("legal-current-read"),
        write_alias=("legal-current-write"),
        core_read_alias=("legal-current-core-read"),
        supplemental_read_alias=("legal-current-supplemental-read"),
    )

    mappings = definition["mappings"]

    embedding_mapping = mappings["properties"]["embedding"]

    assert mappings["dynamic"] == "strict"

    assert embedding_mapping["dims"] == 1024

    assert embedding_mapping["similarity"] == "dot_product"

    assert embedding_mapping["index_options"]["type"] == "int8_hnsw"

    assert definition["aliases"]["legal-current-write"]["is_write_index"] is True


def test_invalid_uppercase_name() -> None:
    with pytest.raises(
        ElasticsearchIndexContractError,
        match="必须使用小写",
    ):
        validate_index_name(
            "Legal-Current",
            "index",
        )


def test_duplicate_aliases_rejected(
    tmp_path: Path,
) -> None:
    inventory_path = tmp_path / "inventory.json"

    write_inventory(inventory_path)

    embedding = load_embedding_artifact_contract(inventory_path)

    with pytest.raises(
        ElasticsearchIndexContractError,
        match="互不相同",
    ):
        build_legal_index_definition(
            embedding=embedding,
            physical_index=("legal-current-v1-000001"),
            read_alias="legal-current",
            write_alias="legal-current",
            core_read_alias=("legal-current-core-read"),
            supplemental_read_alias=("legal-current-supplemental-read"),
        )
