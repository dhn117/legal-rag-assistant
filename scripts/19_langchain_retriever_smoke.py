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

        key, value = line.split(
            "=",
            maxsplit=1,
        )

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
from legal_rag.search.langchain_adapter import (  # noqa: E402
    LegalHybridLangChainRetriever,
)
from legal_rag.search.retriever import (  # noqa: E402
    LegalSearchFilters,
    RetrievalSettings,
    build_default_hybrid_retriever,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=("LangChain 标准 Retriever 法律检索 smoke test"))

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
        default=(PROJECT_ROOT / "data" / "reports" / "langchain_retriever_smoke_report.json"),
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


def document_preview(
    document: Any,
) -> dict[str, Any]:
    metadata = document.metadata

    return {
        "chunk_id": metadata.get("chunk_id"),
        "document_id": metadata.get("document_id"),
        "title": metadata.get("title"),
        "article_number": metadata.get("article_number"),
        "dataset_partition": metadata.get("dataset_partition"),
        "status": metadata.get("status"),
        "channels": metadata.get("retrieval_channels"),
        "bm25_rank": metadata.get("retrieval_bm25_rank"),
        "vector_rank": metadata.get("retrieval_vector_rank"),
        "content_preview": document.page_content[:220],
    }


def main() -> None:
    args = parse_args()

    retrieval_settings = RetrievalSettings()

    embedding_model = build_embedding_model()

    client = build_elasticsearch_client()

    try:
        hybrid_retriever = build_default_hybrid_retriever(
            client=client,
            settings=retrieval_settings,
        )

        langchain_retriever = LegalHybridLangChainRetriever(
            hybrid_retriever=hybrid_retriever,
            embedding_model=embedding_model,
            filters=LegalSearchFilters(
                dataset_partitions=(args.partition,),
                statuses=("effective",),
            ),
        )

        documents = langchain_retriever.invoke(args.query)

    finally:
        client.close()

    previews = [document_preview(document) for document in documents]

    checks = {
        "documents_exist": len(documents) > 0,
        "documents_within_final_top_k": (len(documents) <= retrieval_settings.final_top_k),
        "all_documents_have_content": all(
            bool(document.page_content.strip()) for document in documents
        ),
        "all_documents_have_chunk_id": all(
            bool(document.metadata.get("chunk_id")) for document in documents
        ),
        "all_documents_have_document_id": all(
            bool(document.metadata.get("document_id")) for document in documents
        ),
        "all_documents_partition_matches": all(
            document.metadata.get("dataset_partition") == args.partition for document in documents
        ),
        "all_documents_have_retrieval_channels": all(
            bool(document.metadata.get("retrieval_channels")) for document in documents
        ),
    }

    passed = all(checks.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": (datetime.now(UTC).isoformat()),
        "query": args.query,
        "partition": args.partition,
        "document_count": len(documents),
        "final_top_k": retrieval_settings.final_top_k,
        "previews": previews,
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

    print("\n===== LangChain Retriever Smoke =====")
    print("query:", args.query)
    print("partition:", args.partition)
    print("document_count:", len(documents))
    print("final_top_k:", retrieval_settings.final_top_k)

    for index, item in enumerate(
        previews,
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
        print("preview:", item["content_preview"])

    for name, value in checks.items():
        print(f"{name}: {value}")

    print("passed:", passed)

    print(
        "\n报告文件：",
        args.output.resolve(),
        sep="",
    )

    if not passed:
        raise SystemExit("\nFAIL：LangChain Retriever smoke test 未通过。")

    print("\nPASS：Hybrid Retriever 已成功封装为 LangChain Retriever，并输出标准 Document。")


if __name__ == "__main__":
    main()
