from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]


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


ENV_VALUES = read_dotenv_values(PROJECT_ROOT / ".env")

os.environ.setdefault(
    "CUDA_VISIBLE_DEVICES",
    ENV_VALUES.get("GENERATOR_PHYSICAL_GPU_ID", "2"),
)

os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    ENV_VALUES.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
)

os.environ.setdefault(
    "TOKENIZERS_PARALLELISM",
    ENV_VALUES.get("TOKENIZERS_PARALLELISM", "false"),
)

from langchain_core.documents import Document  # noqa: E402
from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402

from legal_rag.answering import (  # noqa: E402
    AnswerSafetySettings,
    AnswerSettings,
    LegalAnswerResult,
    LegalRagAnswerGenerator,
    QueryScopeAssessment,
    SafeAnswerResult,
    build_query_refusal_result,
    finalize_generated_answer,
)
from legal_rag.answering.polish import (  # noqa: E402
    AnswerPolishSettings,
    polish_safe_answer,
)
from legal_rag.answering.structure import (  # noqa: E402
    AnswerStructureSettings,
    structure_safe_answer,
)
from legal_rag.context import (  # noqa: E402
    ContextPack,
    ContextPackSettings,
    build_context_pack,
)
from legal_rag.conversation import (  # noqa: E402
    ConversationRewriteResult,
    ConversationSettings,
    ConversationTurn,
    SQLiteConversationStore,
    rewrite_followup_query,
)
from legal_rag.embeddings.config import EmbeddingSettings  # noqa: E402
from legal_rag.generation import (  # noqa: E402
    GeneratorSettings,
    build_default_generator,
    validate_generator_model_artifacts,
)
from legal_rag.query import (  # noqa: E402
    QueryProcessingSettings,
    QueryRoute,
    route_query,
)
from legal_rag.reranking import (  # noqa: E402
    RerankerSettings,
    build_default_reranker,
    validate_reranker_model_artifacts,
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


class ApiPipelineError(RuntimeError):
    """API RAG 链路执行失败。"""


@dataclass(frozen=True, slots=True)
class SearchPipelineResult:
    query: str
    retrieval_query: str
    partition: str
    statuses: tuple[str, ...]
    query_route: QueryRoute
    retrieved_documents: tuple[Document, ...]
    reranked_documents: tuple[Document, ...]
    context_pack: ContextPack


@dataclass(frozen=True, slots=True)
class AnswerPipelineResult:
    query: str
    retrieval_query: str
    partition: str
    statuses: tuple[str, ...]
    query_route: QueryRoute
    query_scope: QueryScopeAssessment
    search_result: SearchPipelineResult | None
    raw_answer: LegalAnswerResult | None
    safe_answer: SafeAnswerResult


@dataclass(frozen=True, slots=True)
class ChatPipelineResult:
    conversation_id: str
    turn: ConversationTurn
    rewrite_result: ConversationRewriteResult
    answer_result: AnswerPipelineResult
    recent_turn_count: int


def query_scope_from_route(route: QueryRoute) -> QueryScopeAssessment:
    reason_parts = [*route.reasons, *route.warnings]
    reason = "；".join(reason_parts) if reason_parts else "查询路由完成"

    return QueryScopeAssessment(
        query=route.normalized_query or route.original_query,
        in_scope=route.in_scope and route.supported,
        matched_keywords=route.matched_legal_keywords,
        reason=reason,
    )


class LegalRagApiService:
    """FastAPI 使用的 RAG 服务封装。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._embedding_model: HuggingFaceEmbeddings | None = None
        self._reranker: Any | None = None
        self._generator: Any | None = None

        self.retrieval_settings = RetrievalSettings()
        self.reranker_settings = RerankerSettings()
        self.context_settings = ContextPackSettings()
        self.answer_settings = AnswerSettings()
        self.answer_polish_settings = AnswerPolishSettings()
        self.answer_structure_settings = AnswerStructureSettings()
        self.safety_settings = AnswerSafetySettings()
        self.generator_settings = GeneratorSettings()
        self.embedding_settings = EmbeddingSettings()
        self.query_settings = QueryProcessingSettings()
        self.conversation_settings = ConversationSettings()
        self.conversation_store = SQLiteConversationStore.from_settings(self.conversation_settings)

    def build_embedding_model(self) -> HuggingFaceEmbeddings:
        return HuggingFaceEmbeddings(
            model_name=str(self.embedding_settings.model_path),
            model_kwargs={
                "device": self.embedding_settings.device,
                "local_files_only": self.embedding_settings.local_files_only,
            },
            encode_kwargs={
                "normalize_embeddings": self.embedding_settings.normalize_embeddings,
            },
            show_progress=self.embedding_settings.show_progress,
        )

    def get_embedding_model(self) -> HuggingFaceEmbeddings:
        if self._embedding_model is None:
            self._embedding_model = self.build_embedding_model()

        return self._embedding_model

    def get_reranker(self) -> Any:
        if self._reranker is None:
            self._reranker = build_default_reranker(self.reranker_settings)

        return self._reranker

    def get_generator(self) -> Any:
        if self._generator is None:
            self._generator = build_default_generator(self.generator_settings)

        return self._generator

    def health(self) -> dict[str, Any]:
        client = build_elasticsearch_client()

        try:
            ping = client.ping()
            cluster_health = client.cluster.health()
        finally:
            client.close()

        generator_artifact = validate_generator_model_artifacts(self.generator_settings)
        reranker_artifact = validate_reranker_model_artifacts(self.reranker_settings)
        embedding_path = Path(self.embedding_settings.model_path)

        return {
            "status": "ok" if ping else "degraded",
            "elasticsearch": {
                "ping": ping,
                "cluster_name": cluster_health.get("cluster_name"),
                "status": cluster_health.get("status"),
            },
            "models": {
                "embedding": {
                    "model_path": str(embedding_path),
                    "exists": embedding_path.is_dir(),
                    "physical_gpu_id": self.embedding_settings.physical_gpu_id,
                    "device": self.embedding_settings.device,
                },
                "reranker": reranker_artifact.to_dict(),
                "generator": generator_artifact.to_dict(),
            },
        }

    def search(
        self,
        *,
        query: str,
        partition: str,
        statuses: tuple[str, ...],
    ) -> SearchPipelineResult:
        with self._lock:
            route = route_query(
                query=query,
                settings=self.query_settings,
            )

            if not route.supported:
                reason = "；".join([*route.reasons, *route.warnings])
                raise ApiPipelineError(f"当前查询暂不支持：{reason}")

            effective_partition = (
                route.dataset_partitions[0] if route.dataset_partitions else partition
            )
            effective_statuses = route.statuses if route.statuses else statuses
            retrieval_query = route.rewritten_query or route.normalized_query or query

            client = build_elasticsearch_client()

            try:
                hybrid_retriever = build_default_hybrid_retriever(
                    client=client,
                    settings=self.retrieval_settings,
                )

                langchain_retriever = LegalHybridLangChainRetriever(
                    hybrid_retriever=hybrid_retriever,
                    embedding_model=self.get_embedding_model(),
                    filters=LegalSearchFilters(
                        dataset_partitions=(effective_partition,),
                        statuses=effective_statuses,
                    ),
                )

                retrieved_documents = tuple(langchain_retriever.invoke(retrieval_query))

            finally:
                client.close()

            if not retrieved_documents:
                raise ApiPipelineError("没有检索到可用文档")

            reranked_documents = tuple(
                self.get_reranker().rerank(
                    query=retrieval_query,
                    documents=retrieved_documents,
                )
            )

            if not reranked_documents:
                raise ApiPipelineError("reranker 未返回可用文档")

            context_pack = build_context_pack(
                query=route.normalized_query or query,
                documents=reranked_documents,
                settings=self.context_settings,
            )

            return SearchPipelineResult(
                query=route.normalized_query or query,
                retrieval_query=retrieval_query,
                partition=effective_partition,
                statuses=effective_statuses,
                query_route=route,
                retrieved_documents=retrieved_documents,
                reranked_documents=reranked_documents,
                context_pack=context_pack,
            )

    def answer(
        self,
        *,
        query: str,
        partition: str,
        statuses: tuple[str, ...],
    ) -> AnswerPipelineResult:
        with self._lock:
            route = route_query(
                query=query,
                settings=self.query_settings,
            )

            query_scope = query_scope_from_route(route)

            if not route.supported:
                safe_answer = build_query_refusal_result(
                    query=query,
                    query_scope=query_scope,
                    settings=self.safety_settings,
                )

                return AnswerPipelineResult(
                    query=route.normalized_query or query,
                    retrieval_query=route.rewritten_query or route.normalized_query or query,
                    partition=route.dataset_partitions[0]
                    if route.dataset_partitions
                    else partition,
                    statuses=route.statuses if route.statuses else statuses,
                    query_route=route,
                    query_scope=query_scope,
                    search_result=None,
                    raw_answer=None,
                    safe_answer=safe_answer,
                )

            search_result = self.search(
                query=query,
                partition=partition,
                statuses=statuses,
            )

            answer_generator = LegalRagAnswerGenerator(
                generator=self.get_generator(),
                settings=self.answer_settings,
            )

            raw_answer = answer_generator.generate_answer(context_pack=search_result.context_pack)

            safe_answer = finalize_generated_answer(
                answer_result=raw_answer,
                context_pack=search_result.context_pack,
                query_scope=query_scope,
                settings=self.safety_settings,
            )

            safe_answer = polish_safe_answer(
                safe_answer=safe_answer,
                query=route.normalized_query or query,
                settings=self.answer_polish_settings,
            )

            safe_answer = structure_safe_answer(
                safe_answer=safe_answer,
                query=route.normalized_query or query,
                context_pack=search_result.context_pack,
                settings=self.answer_structure_settings,
            )

            return AnswerPipelineResult(
                query=route.normalized_query or query,
                retrieval_query=search_result.retrieval_query,
                partition=search_result.partition,
                statuses=search_result.statuses,
                query_route=route,
                query_scope=query_scope,
                search_result=search_result,
                raw_answer=raw_answer,
                safe_answer=safe_answer,
            )

    def chat(
        self,
        *,
        conversation_id: str | None,
        query: str,
        partition: str,
        statuses: tuple[str, ...],
    ) -> ChatPipelineResult:
        with self._lock:
            if conversation_id is None or not conversation_id.strip():
                active_conversation_id = self.conversation_store.create_conversation()
            else:
                active_conversation_id = conversation_id.strip()
                self.conversation_store.ensure_conversation(active_conversation_id)

            context = self.conversation_store.get_context(
                conversation_id=active_conversation_id,
                max_turns=self.conversation_settings.max_history_turns,
            )

            rewrite_result = rewrite_followup_query(
                query=query,
                context=context,
                settings=self.conversation_settings,
            )

            answer_result = self.answer(
                query=rewrite_result.standalone_query,
                partition=partition,
                statuses=statuses,
            )

            used_citations: tuple[str, ...] = ()

            citation_validation = answer_result.safe_answer.citation_validation
            if citation_validation is not None:
                used_citations = tuple(citation_validation.used_citations)

            turn = self.conversation_store.add_turn(
                conversation_id=active_conversation_id,
                user_query=query,
                standalone_query=rewrite_result.standalone_query,
                retrieval_query=answer_result.retrieval_query,
                route_type=answer_result.query_route.route_type,
                status=answer_result.safe_answer.status,
                final_answer=answer_result.safe_answer.final_answer,
                used_citations=used_citations,
                metadata={
                    "conversation_rewrite": rewrite_result.to_dict(),
                    "partition": answer_result.partition,
                    "statuses": list(answer_result.statuses),
                    "query_route": answer_result.query_route.to_dict(),
                },
            )

            return ChatPipelineResult(
                conversation_id=active_conversation_id,
                turn=turn,
                rewrite_result=rewrite_result,
                answer_result=answer_result,
                recent_turn_count=len(context.recent_turns),
            )
