from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_dotenv_values(
    env_path: Path,
) -> dict[str, str]:
    values: dict[str, str] = {}

    if not env_path.is_file():
        return values

    for raw_line in env_path.read_text(
        encoding="utf-8",
    ).splitlines():
        line = raw_line.strip()

        if not line or line.startswith("#"):
            continue

        if "=" not in line:
            continue

        key, value = line.split("=", maxsplit=1)

        values[key.strip()] = value.strip().strip("'").strip('"')

    return values


env_values = read_dotenv_values(PROJECT_ROOT / ".env")

physical_gpu_id = env_values.get(
    "EMBEDDING_PHYSICAL_GPU_ID",
    "2",
)

os.environ.setdefault(
    "CUDA_VISIBLE_DEVICES",
    physical_gpu_id,
)

from langchain_huggingface import (  # noqa: E402
    HuggingFaceEmbeddings,
)

from legal_rag.search.client import (  # noqa: E402
    build_elasticsearch_client,
)
from legal_rag.search.config import (  # noqa: E402
    ElasticsearchSettings,
)
from legal_rag.search.index_admin import (  # noqa: E402
    load_legal_index_contract,
    response_body,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("验收 Elasticsearch 中已经写入的法律 Chunk、元数据、BM25 与向量检索")
    )

    parser.add_argument(
        "--contract",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "elasticsearch_index_contract.json"),
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(
            PROJECT_ROOT
            / "data"
            / "reports"
            / "elasticsearch_indexed_documents_validation_report.json"
        ),
    )

    parser.add_argument(
        "--bm25-query",
        type=str,
        default="劳动合同 试用期",
    )

    parser.add_argument(
        "--vector-query",
        type=str,
        default="劳动合同试用期最长多久",
    )

    parser.add_argument(
        "--knn-k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--num-candidates",
        type=int,
        default=100,
    )

    return parser.parse_args()


def get_count(
    client: Any,
    index: str,
) -> int:
    payload = response_body(
        client.count(
            index=index,
        )
    )

    count = payload.get("count")

    if not isinstance(count, int):
        return -1

    return count


def collect_hits(
    response: dict[str, Any],
) -> list[dict[str, Any]]:
    hits_root = response.get(
        "hits",
        {},
    )

    if not isinstance(hits_root, dict):
        return []

    hits = hits_root.get("hits", [])

    if not isinstance(hits, list):
        return []

    return [hit for hit in hits if isinstance(hit, dict)]


def source_contains_terms(
    source: dict[str, Any],
    terms: list[str],
) -> bool:
    text_parts: list[str] = []

    for key in [
        "title",
        "canonical_title",
        "article_heading",
        "article_number",
        "retrieval_text",
        "content",
    ]:
        value = source.get(key)

        if value is not None:
            text_parts.append(str(value))

    joined = "\n".join(text_parts)

    return any(term in joined for term in terms)


def build_embedding_model() -> HuggingFaceEmbeddings:
    model_path = env_values.get(
        "EMBEDDING_MODEL_PATH",
        "/mnt/disk1/dhn/models/bge-m3",
    )

    device = env_values.get(
        "EMBEDDING_DEVICE",
        "cuda:0",
    )

    normalize_value = env_values.get(
        "EMBEDDING_NORMALIZE_EMBEDDINGS",
        "true",
    ).lower()

    normalize_embeddings = normalize_value in {
        "true",
        "1",
        "yes",
        "y",
    }

    return HuggingFaceEmbeddings(
        model_name=model_path,
        model_kwargs={
            "device": device,
            "local_files_only": True,
        },
        encode_kwargs={
            "normalize_embeddings": normalize_embeddings,
        },
        show_progress=False,
    )


def main() -> None:
    args = parse_args()

    if args.knn_k <= 0:
        raise SystemExit("FAIL：knn-k 必须大于 0")

    if args.num_candidates < args.knn_k:
        raise SystemExit("FAIL：num-candidates 不能小于 knn-k")

    settings = ElasticsearchSettings()

    contract = load_legal_index_contract(args.contract.resolve())

    client = build_elasticsearch_client(settings)

    try:
        if client.ping() is not True:
            raise RuntimeError("无法连接 Elasticsearch")

        health = response_body(
            client.cluster.health(
                index=contract.physical_index,
                wait_for_status="yellow",
                timeout="10s",
            )
        )

        counts = {
            contract.read_alias: get_count(
                client,
                contract.read_alias,
            ),
            contract.write_alias: get_count(
                client,
                contract.write_alias,
            ),
            contract.core_read_alias: get_count(
                client,
                contract.core_read_alias,
            ),
            contract.supplemental_read_alias: get_count(
                client,
                contract.supplemental_read_alias,
            ),
        }

        sample_response = response_body(
            client.search(
                index=contract.read_alias,
                size=1,
                query={
                    "match_all": {},
                },
                source=[
                    "chunk_id",
                    "document_id",
                    "dataset_partition",
                    "title",
                    "article_number",
                    "status",
                    "retrieval_text",
                    "embedding",
                ],
            )
        )

        sample_hits = collect_hits(sample_response)

        sample_source: dict[str, Any] = {}

        if sample_hits:
            raw_source = sample_hits[0].get(
                "_source",
                {},
            )

            if isinstance(raw_source, dict):
                sample_source = raw_source

        sample_embedding = sample_source.get(
            "embedding",
            [],
        )

        sample_embedding_dimension = (
            len(sample_embedding) if isinstance(sample_embedding, list) else -1
        )

        core_sample_response = response_body(
            client.search(
                index=contract.core_read_alias,
                size=5,
                query={
                    "match_all": {},
                },
                source=[
                    "dataset_partition",
                    "chunk_id",
                ],
            )
        )

        supplemental_sample_response = response_body(
            client.search(
                index=contract.supplemental_read_alias,
                size=5,
                query={
                    "match_all": {},
                },
                source=[
                    "dataset_partition",
                    "chunk_id",
                ],
            )
        )

        core_hits = collect_hits(core_sample_response)

        supplemental_hits = collect_hits(supplemental_sample_response)

        bm25_response = response_body(
            client.search(
                index=contract.read_alias,
                size=5,
                track_total_hits=True,
                source=[
                    "chunk_id",
                    "title",
                    "article_number",
                    "dataset_partition",
                    "status",
                    "retrieval_text",
                ],
                query={
                    "multi_match": {
                        "query": args.bm25_query,
                        "fields": [
                            "title^3",
                            "canonical_title^3",
                            "article_heading^2",
                            "retrieval_text^2",
                            "content",
                        ],
                    }
                },
            )
        )

        bm25_hits = collect_hits(bm25_response)

    finally:
        client.close()

    embedding_model = build_embedding_model()

    query_vector = embedding_model.embed_query(args.vector_query)

    client = build_elasticsearch_client(settings)

    try:
        vector_response = response_body(
            client.search(
                index=contract.read_alias,
                size=args.knn_k,
                knn={
                    "field": "embedding",
                    "query_vector": query_vector,
                    "k": args.knn_k,
                    "num_candidates": args.num_candidates,
                },
                source=[
                    "chunk_id",
                    "title",
                    "article_number",
                    "dataset_partition",
                    "status",
                    "retrieval_text",
                ],
            )
        )

        vector_hits = collect_hits(vector_response)

    finally:
        client.close()

    bm25_preview = []

    for hit in bm25_hits[:5]:
        source = hit.get("_source", {})

        if not isinstance(source, dict):
            source = {}

        bm25_preview.append(
            {
                "score": hit.get("_score"),
                "chunk_id": source.get("chunk_id"),
                "title": source.get("title"),
                "article_number": source.get("article_number"),
                "dataset_partition": source.get("dataset_partition"),
            }
        )

    vector_preview = []

    for hit in vector_hits[:5]:
        source = hit.get("_source", {})

        if not isinstance(source, dict):
            source = {}

        vector_preview.append(
            {
                "score": hit.get("_score"),
                "chunk_id": source.get("chunk_id"),
                "title": source.get("title"),
                "article_number": source.get("article_number"),
                "dataset_partition": source.get("dataset_partition"),
            }
        )

    expected_counts = {
        contract.read_alias: contract.expected_document_count,
        contract.write_alias: contract.expected_document_count,
        contract.core_read_alias: 53053,
        contract.supplemental_read_alias: 521,
    }

    core_partitions = []

    for hit in core_hits:
        source = hit.get("_source", {})

        if isinstance(source, dict):
            core_partitions.append(source.get("dataset_partition"))

    supplemental_partitions = []

    for hit in supplemental_hits:
        source = hit.get("_source", {})

        if isinstance(source, dict):
            supplemental_partitions.append(source.get("dataset_partition"))

    bm25_term_match = any(
        source_contains_terms(
            hit.get("_source", {}) if isinstance(hit.get("_source"), dict) else {},
            ["劳动", "合同", "试用期"],
        )
        for hit in bm25_hits
    )

    vector_dimension = len(query_vector)

    checks = {
        "cluster_health_not_red": (
            str(health.get("status", ""))
            in {
                "green",
                "yellow",
            }
        ),
        "health_not_timed_out": (health.get("timed_out") is False),
        "read_count_matches": (counts[contract.read_alias] == expected_counts[contract.read_alias]),
        "write_count_matches": (
            counts[contract.write_alias] == expected_counts[contract.write_alias]
        ),
        "core_count_matches": (
            counts[contract.core_read_alias] == expected_counts[contract.core_read_alias]
        ),
        "supplemental_count_matches": (
            counts[contract.supplemental_read_alias]
            == expected_counts[contract.supplemental_read_alias]
        ),
        "sample_document_exists": (len(sample_hits) > 0),
        "sample_has_required_ids": (
            bool(sample_source.get("chunk_id")) and bool(sample_source.get("document_id"))
        ),
        "sample_has_retrieval_text": (bool(sample_source.get("retrieval_text"))),
        "sample_embedding_dimension_matches": (
            sample_embedding_dimension == contract.embedding_dimension
        ),
        "core_alias_only_core": (
            bool(core_partitions) and all(value == "current_core" for value in core_partitions)
        ),
        "supplemental_alias_only_supplemental": (
            bool(supplemental_partitions)
            and all(value == "current_supplemental" for value in supplemental_partitions)
        ),
        "bm25_hits_exist": (len(bm25_hits) > 0),
        "bm25_hits_have_expected_terms": (bm25_term_match),
        "query_vector_dimension_matches": (vector_dimension == contract.embedding_dimension),
        "vector_hits_exist": (len(vector_hits) > 0),
    }

    passed = all(checks.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "physical_index": contract.physical_index,
        "aliases": {
            "read": contract.read_alias,
            "write": contract.write_alias,
            "core_read": contract.core_read_alias,
            "supplemental_read": contract.supplemental_read_alias,
        },
        "health_status": str(health.get("status", "")),
        "health_timed_out": bool(health.get("timed_out", True)),
        "counts": counts,
        "expected_counts": expected_counts,
        "sample_embedding_dimension": sample_embedding_dimension,
        "embedding_dimension": contract.embedding_dimension,
        "bm25_query": args.bm25_query,
        "bm25_hit_count": len(bm25_hits),
        "bm25_preview": bm25_preview,
        "vector_query": args.vector_query,
        "query_vector_dimension": vector_dimension,
        "vector_hit_count": len(vector_hits),
        "vector_preview": vector_preview,
        "checks": checks,
        "passed": passed,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== Elasticsearch 写入后检索验收 =====")

    print(
        "physical_index:",
        contract.physical_index,
    )

    print(
        "health_status:",
        report["health_status"],
    )

    print("counts:", counts)

    print(
        "sample_embedding_dimension:",
        sample_embedding_dimension,
    )

    print(
        "bm25_hit_count:",
        len(bm25_hits),
    )

    for item in bm25_preview:
        print("bm25:", item)

    print(
        "query_vector_dimension:",
        vector_dimension,
    )

    print(
        "vector_hit_count:",
        len(vector_hits),
    )

    for item in vector_preview:
        print("vector:", item)

    for name, value in checks.items():
        print(f"{name}: {value}")

    print("passed:", passed)

    print(
        "\n报告文件：",
        args.output.resolve(),
        sep="",
    )

    if not passed:
        raise SystemExit("\nFAIL：Elasticsearch 写入后检索验收失败。")

    print("\nPASS：Elasticsearch 文档数量、别名过滤、BM25 和向量检索均验证通过。")


if __name__ == "__main__":
    main()
