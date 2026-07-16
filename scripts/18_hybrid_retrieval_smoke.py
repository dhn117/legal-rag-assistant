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

os.environ.setdefault(
    "CUDA_VISIBLE_DEVICES",
    env_values.get(
        "EMBEDDING_PHYSICAL_GPU_ID",
        "2",
    ),
)

from langchain_huggingface import (  # noqa: E402
    HuggingFaceEmbeddings,
)

from legal_rag.search.client import (  # noqa: E402
    build_elasticsearch_client,
)
from legal_rag.search.retriever import (  # noqa: E402
    LegalSearchFilters,
    RetrievalSettings,
    build_default_hybrid_retriever,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=("法律混合检索 BM25 + Vector + RRF smoke test"))

    parser.add_argument(
        "--query",
        type=str,
        default="劳动合同试用期最长多久",
    )

    parser.add_argument(
        "--partition",
        type=str,
        default="current_core",
        choices=[
            "current_core",
            "current_supplemental",
        ],
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "hybrid_retrieval_smoke_report.json"),
    )

    return parser.parse_args()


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


def hit_preview(
    hit: Any,
) -> dict[str, Any]:
    source = hit.source

    return {
        "chunk_id": hit.chunk_id,
        "document_id": hit.document_id,
        "title": source.get("title"),
        "article_number": source.get("article_number"),
        "dataset_partition": source.get("dataset_partition"),
        "status": source.get("status"),
        "fused_score": getattr(hit, "fused_score", None),
        "bm25_rank": getattr(hit, "bm25_rank", None),
        "vector_rank": getattr(hit, "vector_rank", None),
        "bm25_score": getattr(hit, "bm25_score", None),
        "vector_score": getattr(hit, "vector_score", None),
        "channels": list(getattr(hit, "channels", ())),
        "retrieval_text_preview": str(source.get("retrieval_text", ""))[:180],
    }


def main() -> None:
    args = parse_args()

    retrieval_settings = RetrievalSettings()

    embedding_model = build_embedding_model()

    query_vector = embedding_model.embed_query(args.query)

    client = build_elasticsearch_client()

    try:
        retriever = build_default_hybrid_retriever(
            client=client,
            settings=retrieval_settings,
        )

        result = retriever.hybrid_search(
            query=args.query,
            query_vector=query_vector,
            filters=LegalSearchFilters(
                dataset_partitions=(args.partition,),
                statuses=("effective",),
            ),
        )

    finally:
        client.close()

    bm25_count = len(result.bm25_hits)
    vector_count = len(result.vector_hits)
    fused_count = len(result.fused_hits)

    fused_previews = [hit_preview(hit) for hit in result.fused_hits]

    checks = {
        "query_vector_dimension_positive": (len(query_vector) > 0),
        "bm25_hits_exist": bm25_count > 0,
        "vector_hits_exist": vector_count > 0,
        "fused_hits_exist": fused_count > 0,
        "fused_hits_within_final_top_k": (fused_count <= retrieval_settings.final_top_k),
        "all_fused_partition_matches": all(
            item.get("dataset_partition") == args.partition
            for item in [hit.source for hit in result.fused_hits]
        ),
    }

    passed = all(checks.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "query": args.query,
        "partition": args.partition,
        "embedding_dimension": len(query_vector),
        "retrieval_settings": {
            "bm25_top_k": retrieval_settings.bm25_top_k,
            "vector_top_k": retrieval_settings.vector_top_k,
            "vector_num_candidates": (retrieval_settings.vector_num_candidates),
            "rrf_top_k": retrieval_settings.rrf_top_k,
            "rrf_k": retrieval_settings.rrf_k,
            "final_top_k": retrieval_settings.final_top_k,
        },
        "bm25_count": bm25_count,
        "vector_count": vector_count,
        "fused_count": fused_count,
        "fused_previews": fused_previews,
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

    print("\n===== Hybrid Retrieval Smoke =====")
    print("query:", args.query)
    print("partition:", args.partition)
    print("embedding_dimension:", len(query_vector))
    print("bm25_count:", bm25_count)
    print("vector_count:", vector_count)
    print("fused_count:", fused_count)

    for index, item in enumerate(
        fused_previews,
        start=1,
    ):
        print(
            f"\n[{index}]",
            item["title"],
            item["article_number"],
            item["dataset_partition"],
        )
        print("channels:", item["channels"])
        print("bm25_rank:", item["bm25_rank"])
        print("vector_rank:", item["vector_rank"])
        print("preview:", item["retrieval_text_preview"])

    for name, value in checks.items():
        print(f"{name}: {value}")

    print("passed:", passed)
    print(
        "\n报告文件：",
        args.output.resolve(),
        sep="",
    )

    if not passed:
        raise SystemExit("\nFAIL：Hybrid Retrieval smoke test 未通过。")

    print("\nPASS：BM25、向量检索、RRF 融合和分区过滤均通过。")


if __name__ == "__main__":
    main()
