from __future__ import annotations

import gc
import json
import os
from dataclasses import dataclass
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
    AnswerSafetySettings,
    AnswerSettings,
    LegalRagAnswerGenerator,
    assess_query_scope,
    build_query_refusal_result,
    finalize_generated_answer,
)
from legal_rag.context import (  # noqa: E402
    ContextPack,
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


@dataclass(frozen=True, slots=True)
class SmokeCase:
    case_id: str
    query: str
    partition: str
    expected_refusal: bool


@dataclass(slots=True)
class PreparedCase:
    smoke_case: SmokeCase
    query_scope: Any
    context_pack: ContextPack | None
    retrieved_document_count: int
    reranked_document_count: int


def build_cases() -> tuple[SmokeCase, ...]:
    return (
        SmokeCase(
            case_id="labor_probation_max",
            query="劳动合同试用期最长多久",
            partition="current_core",
            expected_refusal=False,
        ),
        SmokeCase(
            case_id="part_time_probation",
            query="非全日制用工可以约定试用期吗",
            partition="current_core",
            expected_refusal=False,
        ),
        SmokeCase(
            case_id="illegal_probation_liability",
            query="违法约定试用期有什么法律责任",
            partition="current_core",
            expected_refusal=False,
        ),
        SmokeCase(
            case_id="short_contract_probation",
            query="劳动合同期限不满三个月可以约定试用期吗",
            partition="current_core",
            expected_refusal=False,
        ),
        SmokeCase(
            case_id="off_topic_weather",
            query="今天北京天气怎么样",
            partition="current_core",
            expected_refusal=True,
        ),
    )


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


def prepare_cases(
    *,
    cases: tuple[SmokeCase, ...],
    safety_settings: AnswerSafetySettings,
    retrieval_settings: RetrievalSettings,
    reranker_settings: RerankerSettings,
    context_settings: ContextPackSettings,
) -> list[PreparedCase]:
    embedding_model = build_embedding_model()

    client = build_elasticsearch_client()

    prepared: list[PreparedCase] = []

    try:
        hybrid_retriever = build_default_hybrid_retriever(
            client=client,
            settings=retrieval_settings,
        )

        reranker = build_default_reranker(reranker_settings)

        for smoke_case in cases:
            query_scope = assess_query_scope(
                query=smoke_case.query,
                settings=safety_settings,
            )

            if not query_scope.in_scope:
                prepared.append(
                    PreparedCase(
                        smoke_case=smoke_case,
                        query_scope=query_scope,
                        context_pack=None,
                        retrieved_document_count=0,
                        reranked_document_count=0,
                    )
                )
                continue

            langchain_retriever = LegalHybridLangChainRetriever(
                hybrid_retriever=hybrid_retriever,
                embedding_model=embedding_model,
                filters=LegalSearchFilters(
                    dataset_partitions=(smoke_case.partition,),
                    statuses=("effective",),
                ),
            )

            retrieved_documents = langchain_retriever.invoke(smoke_case.query)

            reranked_documents = reranker.rerank(
                query=smoke_case.query,
                documents=retrieved_documents,
            )

            context_pack = build_context_pack(
                query=smoke_case.query,
                documents=reranked_documents,
                settings=context_settings,
            )

            prepared.append(
                PreparedCase(
                    smoke_case=smoke_case,
                    query_scope=query_scope,
                    context_pack=context_pack,
                    retrieved_document_count=len(retrieved_documents),
                    reranked_document_count=len(reranked_documents),
                )
            )

    finally:
        client.close()

    del embedding_model

    try:
        del reranker
    except UnboundLocalError:
        pass

    release_cuda_memory()

    return prepared


def main() -> None:
    cases = build_cases()

    retrieval_settings = RetrievalSettings()
    reranker_settings = RerankerSettings()
    context_settings = ContextPackSettings()
    answer_settings = AnswerSettings()
    safety_settings = AnswerSafetySettings()
    generator_settings = GeneratorSettings()

    prepared_cases = prepare_cases(
        cases=cases,
        safety_settings=safety_settings,
        retrieval_settings=retrieval_settings,
        reranker_settings=reranker_settings,
        context_settings=context_settings,
    )

    generator = build_default_generator(generator_settings)

    answer_generator = LegalRagAnswerGenerator(
        generator=generator,
        settings=answer_settings,
    )

    case_reports: list[dict[str, Any]] = []

    for prepared in prepared_cases:
        smoke_case = prepared.smoke_case

        if prepared.context_pack is None:
            safe_result = build_query_refusal_result(
                query=smoke_case.query,
                query_scope=prepared.query_scope,
                settings=safety_settings,
            )

            case_passed = (
                smoke_case.expected_refusal
                and safe_result.status == "refused"
                and safe_result.passed
            )

            case_reports.append(
                {
                    "case_id": smoke_case.case_id,
                    "query": smoke_case.query,
                    "expected_refusal": smoke_case.expected_refusal,
                    "retrieved_document_count": 0,
                    "reranked_document_count": 0,
                    "context_evidence_count": 0,
                    "safe_answer": safe_result.to_dict(),
                    "case_passed": case_passed,
                }
            )
            continue

        answer_result = answer_generator.generate_answer(context_pack=prepared.context_pack)

        safe_result = finalize_generated_answer(
            answer_result=answer_result,
            context_pack=prepared.context_pack,
            query_scope=prepared.query_scope,
            settings=safety_settings,
        )

        citation_validation = safe_result.citation_validation

        case_checks = {
            "expected_not_refused": (smoke_case.expected_refusal is False),
            "retrieved_count_matches": (
                prepared.retrieved_document_count == retrieval_settings.final_top_k
            ),
            "reranked_count_matches": (
                prepared.reranked_document_count == reranker_settings.final_top_k
            ),
            "context_count_matches": (
                len(prepared.context_pack.evidence) == context_settings.max_items
            ),
            "safe_answer_passed": safe_result.passed,
            "answered_status": safe_result.status == "answered",
            "citation_validation_passed": (
                citation_validation is not None and citation_validation.passed
            ),
            "invalid_citations_empty": (
                citation_validation is not None and len(citation_validation.invalid_citations) == 0
            ),
            "disclaimer_present": safe_result.disclaimer_present,
        }

        case_passed = all(case_checks.values())

        case_reports.append(
            {
                "case_id": smoke_case.case_id,
                "query": smoke_case.query,
                "expected_refusal": smoke_case.expected_refusal,
                "retrieved_document_count": prepared.retrieved_document_count,
                "reranked_document_count": prepared.reranked_document_count,
                "context_evidence_count": len(prepared.context_pack.evidence),
                "context_pack": prepared.context_pack.to_dict(),
                "raw_answer": answer_result.to_dict(),
                "safe_answer": safe_result.to_dict(),
                "case_checks": case_checks,
                "case_passed": case_passed,
            }
        )

    passed = all(item["case_passed"] for item in case_reports)

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "case_count": len(case_reports),
        "passed_case_count": sum(1 for item in case_reports if item["case_passed"]),
        "settings": {
            "retrieval_final_top_k": retrieval_settings.final_top_k,
            "reranker_final_top_k": reranker_settings.final_top_k,
            "context_max_items": context_settings.max_items,
            "answer_max_new_tokens": answer_settings.max_new_tokens,
            "min_evidence_count": safety_settings.min_evidence_count,
            "min_top_rerank_score": safety_settings.min_top_rerank_score,
            "generator_model_path": str(generator_settings.model_path),
        },
        "cases": case_reports,
        "passed": passed,
    }

    output = PROJECT_ROOT / "data" / "reports" / "rag_answer_batch_smoke_report.json"

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== RAG Answer Batch Smoke =====")
    print("case_count:", report["case_count"])
    print("passed_case_count:", report["passed_case_count"])
    print("passed:", passed)

    for item in case_reports:
        safe_answer = item["safe_answer"]

        print("\n---", item["case_id"], "---")
        print("query:", item["query"])
        print("expected_refusal:", item["expected_refusal"])
        print("status:", safe_answer["status"])
        print("case_passed:", item["case_passed"])
        print("answer:")
        print(safe_answer["final_answer"][:800])

    print("\n报告文件：", output.resolve(), sep="")

    if not passed:
        raise SystemExit("\nFAIL：多问题 RAG Answer smoke test 未通过。")

    print("\nPASS：答案安全门控与多问题 smoke 测试通过。")


if __name__ == "__main__":
    main()
