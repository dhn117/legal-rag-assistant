from __future__ import annotations

import argparse
import gc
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
        "GENERATOR_PHYSICAL_GPU_ID",
        "2",
    ),
)

from langchain_huggingface import (  # noqa: E402
    HuggingFaceEmbeddings,
)

from legal_rag.answering import (  # noqa: E402
    AnswerSettings,
    LegalRagAnswerGenerator,
)
from legal_rag.context import (  # noqa: E402
    ContextPackSettings,
    build_context_pack,
)
from legal_rag.generation import (  # noqa: E402
    GeneratorSettings,
    build_default_generator,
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
    parser = argparse.ArgumentParser(description=("完整 RAG 法律回答 smoke test"))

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
        default=(PROJECT_ROOT / "data" / "reports" / "rag_answer_smoke_report.json"),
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


def release_cuda_memory() -> None:
    gc.collect()

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    except Exception:
        return


def main() -> None:
    args = parse_args()

    retrieval_settings = RetrievalSettings()
    reranker_settings = RerankerSettings()
    context_settings = ContextPackSettings()
    answer_settings = AnswerSettings()
    generator_settings = GeneratorSettings()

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

    context_payload = context_pack.to_dict()

    del embedding_model
    del reranker
    release_cuda_memory()

    generator = build_default_generator(generator_settings)

    answer_generator = LegalRagAnswerGenerator(
        generator=generator,
        settings=answer_settings,
    )

    answer_result = answer_generator.generate_answer(context_pack=context_pack)

    checks = {
        "retrieved_documents_exist": (len(retrieved_documents) > 0),
        "reranked_documents_exist": (len(reranked_documents) > 0),
        "context_evidence_count_positive": (len(context_pack.evidence) > 0),
        "final_answer_not_empty": bool(answer_result.final_answer.strip()),
        "citation_validation_passed": (answer_result.citation_validation.passed),
        "invalid_citations_empty": (len(answer_result.citation_validation.invalid_citations) == 0),
        "generation_output_tokens_positive": (
            answer_result.generation.output_token_count is not None
            and answer_result.generation.output_token_count > 0
        ),
    }

    passed = all(checks.values())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "query": args.query,
        "partition": args.partition,
        "retrieved_document_count": len(retrieved_documents),
        "reranked_document_count": len(reranked_documents),
        "context_evidence_count": len(context_pack.evidence),
        "context_pack": context_payload,
        "answer": answer_result.to_dict(),
        "settings": {
            "retrieval_final_top_k": retrieval_settings.final_top_k,
            "reranker_final_top_k": reranker_settings.final_top_k,
            "context_max_items": context_settings.max_items,
            "answer_max_new_tokens": answer_settings.max_new_tokens,
            "generator_model_path": str(generator_settings.model_path),
            "generator_device": generator_settings.device,
        },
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

    print("\n===== RAG Answer Smoke =====")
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
        len(context_pack.evidence),
    )
    print(
        "used_citations:",
        answer_result.citation_validation.used_citations,
    )
    print(
        "invalid_citations:",
        answer_result.citation_validation.invalid_citations,
    )

    print("\n最终回答：")
    print(answer_result.final_answer)

    for name, value in checks.items():
        print(f"{name}: {value}")

    print("passed:", passed)
    print("\n报告文件：", args.output.resolve(), sep="")

    if not passed:
        raise SystemExit("\nFAIL：RAG Answer smoke test 未通过。")

    print("\nPASS：Qwen 已成功接入 Context Pack，并生成带合法引用的法律回答。")


if __name__ == "__main__":
    main()
