from __future__ import annotations

import argparse
import gc
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def read_dotenv_values(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}

    if not env_path.is_file():
        return values

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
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
    env_values.get("GENERATOR_PHYSICAL_GPU_ID", "1"),
)

os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    env_values.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
)

os.environ.setdefault(
    "TOKENIZERS_PARALLELISM",
    env_values.get("TOKENIZERS_PARALLELISM", "false"),
)

from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402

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
from legal_rag.evaluation import (  # noqa: E402
    EvaluationCase,
    EvaluationEvidence,
    EvaluationOutcome,
    evaluate_case_result,
    load_evaluation_cases,
)
from legal_rag.generation import (  # noqa: E402
    GeneratorSettings,
    build_default_generator,
)
from legal_rag.reranking import (  # noqa: E402
    RerankerSettings,
    build_default_reranker,
)
from legal_rag.search.client import build_elasticsearch_client  # noqa: E402
from legal_rag.search.langchain_adapter import (  # noqa: E402
    LegalHybridLangChainRetriever,
)
from legal_rag.search.retriever import (  # noqa: E402
    LegalSearchFilters,
    RetrievalSettings,
    build_default_hybrid_retriever,
)


@dataclass(slots=True)
class PreparedEvaluationCase:
    case: EvaluationCase
    query_scope: Any
    context_pack: ContextPack | None
    retrieved_document_count: int
    reranked_document_count: int
    preparation_error: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="运行法律 RAG 固定评测集")

    parser.add_argument(
        "--cases",
        type=Path,
        default=PROJECT_ROOT / "data" / "evaluation" / "legal_rag_eval_cases.jsonl",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "reports" / "rag_eval_suite_report.json",
    )

    return parser.parse_args()


def build_embedding_model() -> HuggingFaceEmbeddings:
    model_path = env_values.get(
        "EMBEDDING_MODEL_PATH",
        "/mnt/disk1/dhn/models/bge-m3",
    )

    device = env_values.get("EMBEDDING_DEVICE", "cuda:0")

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
    cases: tuple[EvaluationCase, ...],
    retrieval_settings: RetrievalSettings,
    reranker_settings: RerankerSettings,
    context_settings: ContextPackSettings,
    safety_settings: AnswerSafetySettings,
) -> list[PreparedEvaluationCase]:
    embedding_model = build_embedding_model()
    client = build_elasticsearch_client()
    prepared: list[PreparedEvaluationCase] = []

    try:
        hybrid_retriever = build_default_hybrid_retriever(
            client=client,
            settings=retrieval_settings,
        )

        reranker = build_default_reranker(reranker_settings)

        for index, case in enumerate(cases, start=1):
            print(f"\n[{index}/{len(cases)}] prepare {case.case_id}: {case.query}")

            query_scope = assess_query_scope(
                query=case.query,
                settings=safety_settings,
            )

            if not query_scope.in_scope:
                prepared.append(
                    PreparedEvaluationCase(
                        case=case,
                        query_scope=query_scope,
                        context_pack=None,
                        retrieved_document_count=0,
                        reranked_document_count=0,
                    )
                )
                print("scope: refused before retrieval")
                continue

            try:
                langchain_retriever = LegalHybridLangChainRetriever(
                    hybrid_retriever=hybrid_retriever,
                    embedding_model=embedding_model,
                    filters=LegalSearchFilters(
                        dataset_partitions=(case.partition,),
                        statuses=case.statuses,
                    ),
                )

                retrieved_documents = langchain_retriever.invoke(case.query)

                reranked_documents = reranker.rerank(
                    query=case.query,
                    documents=retrieved_documents,
                )

                context_pack = build_context_pack(
                    query=case.query,
                    documents=reranked_documents,
                    settings=context_settings,
                )

                prepared.append(
                    PreparedEvaluationCase(
                        case=case,
                        query_scope=query_scope,
                        context_pack=context_pack,
                        retrieved_document_count=len(retrieved_documents),
                        reranked_document_count=len(reranked_documents),
                    )
                )

                print(
                    "prepared:",
                    len(retrieved_documents),
                    len(reranked_documents),
                    len(context_pack.evidence),
                )

            except Exception as exc:
                prepared.append(
                    PreparedEvaluationCase(
                        case=case,
                        query_scope=query_scope,
                        context_pack=None,
                        retrieved_document_count=0,
                        reranked_document_count=0,
                        preparation_error=str(exc),
                    )
                )
                print("preparation_error:", exc)

    finally:
        client.close()

    del embedding_model

    try:
        del reranker
    except UnboundLocalError:
        pass

    release_cuda_memory()

    return prepared


def evidence_from_context_pack(
    context_pack: ContextPack | None,
) -> tuple[EvaluationEvidence, ...]:
    if context_pack is None:
        return ()

    payload = context_pack.to_dict()
    evidence: list[EvaluationEvidence] = []

    for item in payload["evidence"]:
        evidence.append(
            EvaluationEvidence(
                citation_id=str(item["citation_id"]),
                title=str(item["title"]),
                article_number=(
                    str(item["article_number"]) if item.get("article_number") is not None else None
                ),
                content=str(item["content"]),
            )
        )

    return tuple(evidence)


def refusal_outcome(
    *,
    prepared: PreparedEvaluationCase,
    safety_settings: AnswerSafetySettings,
) -> EvaluationOutcome:
    safe_answer = build_query_refusal_result(
        query=prepared.case.query,
        query_scope=prepared.query_scope,
        settings=safety_settings,
    )

    return EvaluationOutcome(
        case_id=prepared.case.case_id,
        query=prepared.case.query,
        status=safe_answer.status,
        final_answer=safe_answer.final_answer,
        pipeline_passed=safe_answer.passed,
        disclaimer_present=safe_answer.disclaimer_present,
        retrieved_document_count=prepared.retrieved_document_count,
        reranked_document_count=prepared.reranked_document_count,
        context_evidence_count=0,
        evidence=(),
        used_citations=(),
        invalid_citations=(),
        error=prepared.preparation_error,
    )


def error_outcome(
    *,
    case: EvaluationCase,
    exc: Exception | str,
) -> EvaluationOutcome:
    return EvaluationOutcome(
        case_id=case.case_id,
        query=case.query,
        status="error",
        final_answer="",
        pipeline_passed=False,
        disclaimer_present=False,
        retrieved_document_count=0,
        reranked_document_count=0,
        context_evidence_count=0,
        evidence=(),
        used_citations=(),
        invalid_citations=(),
        error=str(exc),
    )


def answer_outcome(
    *,
    prepared: PreparedEvaluationCase,
    answer_generator: LegalRagAnswerGenerator,
    safety_settings: AnswerSafetySettings,
) -> EvaluationOutcome:
    if prepared.context_pack is None:
        if prepared.preparation_error is not None:
            return error_outcome(
                case=prepared.case,
                exc=prepared.preparation_error,
            )

        return refusal_outcome(
            prepared=prepared,
            safety_settings=safety_settings,
        )

    answer_result = answer_generator.generate_answer(context_pack=prepared.context_pack)

    safe_answer = finalize_generated_answer(
        answer_result=answer_result,
        context_pack=prepared.context_pack,
        query_scope=prepared.query_scope,
        settings=safety_settings,
    )

    citation_validation = safe_answer.citation_validation

    used_citations = citation_validation.used_citations if citation_validation is not None else ()

    invalid_citations = (
        citation_validation.invalid_citations if citation_validation is not None else ()
    )

    return EvaluationOutcome(
        case_id=prepared.case.case_id,
        query=prepared.case.query,
        status=safe_answer.status,
        final_answer=safe_answer.final_answer,
        pipeline_passed=safe_answer.passed,
        disclaimer_present=safe_answer.disclaimer_present,
        retrieved_document_count=prepared.retrieved_document_count,
        reranked_document_count=prepared.reranked_document_count,
        context_evidence_count=len(prepared.context_pack.evidence),
        evidence=evidence_from_context_pack(prepared.context_pack),
        used_citations=used_citations,
        invalid_citations=invalid_citations,
    )


def main() -> None:
    args = parse_args()

    cases = load_evaluation_cases(args.cases)

    retrieval_settings = RetrievalSettings()
    reranker_settings = RerankerSettings()
    context_settings = ContextPackSettings()
    answer_settings = AnswerSettings()
    safety_settings = AnswerSafetySettings()
    generator_settings = GeneratorSettings()

    prepared_cases = prepare_cases(
        cases=cases,
        retrieval_settings=retrieval_settings,
        reranker_settings=reranker_settings,
        context_settings=context_settings,
        safety_settings=safety_settings,
    )

    generator = build_default_generator(generator_settings)

    answer_generator = LegalRagAnswerGenerator(
        generator=generator,
        settings=answer_settings,
    )

    results = []

    for index, prepared in enumerate(prepared_cases, start=1):
        case = prepared.case

        print(f"\n[{index}/{len(prepared_cases)}] evaluate {case.case_id}: {case.query}")

        try:
            outcome = answer_outcome(
                prepared=prepared,
                answer_generator=answer_generator,
                safety_settings=safety_settings,
            )

        except Exception as exc:
            outcome = error_outcome(
                case=case,
                exc=exc,
            )

        evaluation_result = evaluate_case_result(
            case=case,
            outcome=outcome,
        )

        print("status:", outcome.status)
        print("passed:", evaluation_result.passed)

        failed_checks = [
            name for name, passed in evaluation_result.checks.items() if passed is not True
        ]

        print("failed_checks:", failed_checks)

        if outcome.error:
            print("error:", outcome.error)

        results.append(evaluation_result)

    passed_case_count = sum(1 for result in results if result.passed)
    case_count = len(results)
    failed_cases = [result.case_id for result in results if not result.passed]

    report: dict[str, Any] = {
        "schema_version": "1.1",
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "cases_path": str(args.cases.resolve()),
        "case_count": case_count,
        "passed_case_count": passed_case_count,
        "failed_case_count": case_count - passed_case_count,
        "failed_cases": failed_cases,
        "pass_rate": passed_case_count / case_count if case_count else 0.0,
        "results": [result.to_dict() for result in results],
        "passed": passed_case_count == case_count,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n===== RAG Evaluation Suite =====")
    print("case_count:", report["case_count"])
    print("passed_case_count:", report["passed_case_count"])
    print("failed_case_count:", report["failed_case_count"])
    print("pass_rate:", report["pass_rate"])
    print("failed_cases:", failed_cases)
    print("passed:", report["passed"])
    print("\n报告文件：", args.output.resolve(), sep="")

    if not report["passed"]:
        raise SystemExit("\nFAIL：RAG 固定评测集未全部通过。")

    print("\nPASS：RAG 固定评测集全部通过。")


if __name__ == "__main__":
    main()
