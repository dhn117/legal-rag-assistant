import json
from pathlib import Path

import pytest

from legal_rag.search.index_admin import (
    load_legal_index_contract,
    sha256_json,
    validate_live_index_state,
)
from legal_rag.search.index_contract import (
    ElasticsearchIndexContractError,
    EmbeddingArtifactContract,
    build_legal_index_definition,
)


def build_report() -> dict[str, object]:
    embedding = EmbeddingArtifactContract(
        dimension=1024,
        dtype="float32",
        normalize_embeddings=True,
        total_vector_count=53574,
        model_manifest_sha256=("a" * 64),
        partitions=(
            "current_core",
            "current_supplemental",
        ),
    )

    definition = build_legal_index_definition(
        embedding=embedding,
        physical_index=("legal-current-v1-000001"),
        read_alias=("legal-current-read"),
        write_alias=("legal-current-write"),
        core_read_alias=("legal-current-core-read"),
        supplemental_read_alias=("legal-current-supplemental-read"),
    )

    return {
        "passed": True,
        "cluster_modified": False,
        "physical_index": ("legal-current-v1-000001"),
        "aliases": {
            "read": ("legal-current-read"),
            "write": ("legal-current-write"),
            "core_read": ("legal-current-core-read"),
            "supplemental_read": ("legal-current-supplemental-read"),
        },
        "index_definition_sha256": (sha256_json(definition)),
        "index_definition": definition,
    }


def test_load_legal_index_contract(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "contract.json"

    report_path.write_text(
        json.dumps(build_report()),
        encoding="utf-8",
    )

    contract = load_legal_index_contract(report_path)

    assert contract.physical_index == "legal-current-v1-000001"

    assert contract.embedding_dimension == 1024

    assert contract.expected_document_count == 53574


def test_reject_tampered_definition(
    tmp_path: Path,
) -> None:
    report = build_report()

    definition = report["index_definition"]

    assert isinstance(
        definition,
        dict,
    )

    definition["settings"] = {"number_of_shards": 2}

    report_path = tmp_path / "contract.json"

    report_path.write_text(
        json.dumps(report),
        encoding="utf-8",
    )

    with pytest.raises(
        ElasticsearchIndexContractError,
        match="SHA-256",
    ):
        load_legal_index_contract(report_path)


def test_validate_live_index_state(
    tmp_path: Path,
) -> None:
    report_path = tmp_path / "contract.json"

    report_path.write_text(
        json.dumps(build_report()),
        encoding="utf-8",
    )

    contract = load_legal_index_contract(report_path)

    definition = contract.definition

    index_name = contract.physical_index

    mapping_response = {index_name: {"mappings": (definition["mappings"])}}

    settings_response = {
        index_name: {
            "settings": {
                "index": {
                    "number_of_shards": "1",
                    "number_of_replicas": "0",
                    "refresh_interval": "30s",
                    "analysis": (definition["settings"]["analysis"]),
                }
            }
        }
    }

    alias_response = {index_name: {"aliases": (definition["aliases"])}}

    analyze_response = {
        "tokens": [
            {"token": "劳动"},
            {"token": "合同法"},
        ]
    }

    count_response = {"count": 0}

    health_response = {
        "status": "green",
        "timed_out": False,
    }

    checks = validate_live_index_state(
        contract=contract,
        mapping_response=(mapping_response),
        settings_response=(settings_response),
        alias_response=(alias_response),
        analyze_response=(analyze_response),
        count_response=(count_response),
        health_response=(health_response),
    )

    assert checks

    assert all(checks.values())
