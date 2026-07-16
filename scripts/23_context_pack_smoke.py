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
        "RERANKER_PHYSICAL_GPU_ID",
        "2",
    ),
)

from langchain_huggingface import (  # noqa: E402
    HuggingFaceEmbeddings,
)

from legal_rag.context import (  # noqa: E402
    ContextPackSettings,
    build_context_pack,
)
from legal_rag.reranking import (  # noqa: E402
    RerankerSettings,
    build_default_reranker,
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
    parser = argparse.ArgumentParser(description=("构建法律 RAG Context Pack smoke test"))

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
        default=(PROJECT_ROOT / "data" / "reports" / "context_pack_smoke_report.json"),
    )

    parser.add_argument(
        "--prompt-output",
        type=Path,
        default=(PROJECT_ROOT / "data" / "reports" / "context_pack_prompt_context.txt"),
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


def main() -> None:
    args = parse_args()

    retrieval_settings = RetrievalSettings()
    reranker_settings = RerankerSettings()
    context_settings = ContextPackSettings()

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

        retrieved_documents = langchain_retriever.invoke(args.query)

    finally:
        client.close()

    reranker = build_default_reranker(reranker_settings)

    reranked_documents = reranker.rerank(
        query=args.query,
        documents=retrieved_documents,
    )

    context_pack = build_context_pack(
        query=args.query,
        documents=reranked_documents,
        settings=context_settings,
    )

    prompt_context = context_pack.to_prompt_context(
        include_scores=context_settings.include_scores,
    )

    pack_payload = context_pack.to_dict()

    evidence = pack_payload["evidence"]

    checks = {
        "retrieved_documents_exist": (len(retrieved_documents) > 0),
        "reranked_documents_exist": (len(reranked_documents) > 0),
        "evidence_count_matches": (
            len(evidence)
            == min(
                context_settings.max_items,
                len(reranked_documents),
            )
        ),
        "evidence_count_positive": (len(evidence) > 0),
        "all_evidence_have_citation_id": all(bool(item.get("citation_id")) for item in evidence),
        "all_evidence_have_title": all(bool(item.get("title")) for item in evidence),
        "all_evidence_have_content": all(bool(item.get("content")) for item in evidence),
        "all_evidence_have_chunk_id": all(bool(item.get("chunk_id")) for item in evidence),
        "all_evidence_have_document_id": all(bool(item.get("document_id")) for item in evidence),
        "all_evidence_partition_matches": all(
            item.get("dataset_partition") == args.partition for item in evidence
        ),
        "all_evidence_have_rerank_score": all(
            item.get("rerank_score") is not None for item in evidence
        ),
        "prompt_contains_citations": ("[C1]" in prompt_context),
        "prompt_contains_answer_rules": ("只能依据【可用法律证据】回答" in prompt_context),
    }

    passed = all(checks.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "query": args.query,
        "partition": args.partition,
        "retrieved_document_count": len(retrieved_documents),
        "reranked_document_count": len(reranked_documents),
        "context_evidence_count": len(evidence),
        "context_pack": pack_payload,
        "prompt_context_path": str(args.prompt_output.resolve()),
        "checks": checks,
        "passed": passed,
    }

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.prompt_output.parent.mkdir(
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

    args.prompt_output.write_text(
        prompt_context,
        encoding="utf-8",
    )

    print("\n===== Context Pack Smoke =====")
    print("query:", args.query)
    print("partition:", args.partition)
    print(
        "retrieved_document_count:",
        len(retrieved_documents),
    )
    print(
        "reranked_document_count:",
        len(reranked_documents),
    )
    print(
        "context_evidence_count:",
        len(evidence),
    )

    for item in evidence:
        print(
            "\n",
            f"[{item['citation_id']}]",
            item["title"],
            item.get("article_number"),
            item.get("status"),
        )
        print(
            "rerank_score:",
            item.get("rerank_score"),
        )
        print(
            "content_preview:",
            str(item["content"])[:180],
        )

    for name, value in checks.items():
        print(f"{name}: {value}")

    print("passed:", passed)

    print(
        "\nJSON 报告：",
        args.output.resolve(),
        sep="",
    )

    print(
        "Prompt Context：",
        args.prompt_output.resolve(),
        sep="",
    )

    if not passed:
        raise SystemExit("\nFAIL：Context Pack smoke test 未通过。")

    print("\nPASS：Context Pack 已构建完成，可供后续 Qwen 严格引用生成使用。")


if __name__ == "__main__":
    main()
