from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
)
from contextlib import asynccontextmanager
from typing import Any, TypeVar

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    Response,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from legal_rag.api.config import ApiSettings
from legal_rag.api.log_utils import (
    configure_api_logging,
    log_api_event,
)
from legal_rag.api.pipeline import (
    ApiPipelineError,
    LegalRagApiService,
)
from legal_rag.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    ApiErrorResponse,
    ChatRequest,
    ChatResponse,
    CitationValidationPayload,
    ConversationRewritePayload,
    EvidenceItem,
    HealthResponse,
    QueryRoutePayload,
    SearchRequest,
    SearchResponse,
)

T = TypeVar("T")


async def run_with_timeout(
    *,
    operation: str,
    func: Callable[[], T],
    timeout_seconds: int,
) -> T:
    try:
        result = await asyncio.wait_for(
            run_in_threadpool(func),
            timeout=timeout_seconds,
        )

        return result

    except TimeoutError as exc:
        raise ApiPipelineError(f"{operation} 超时，超过 {timeout_seconds} 秒") from exc


def evidence_items_from_context_pack(
    context_pack_payload: dict[str, Any],
) -> list[EvidenceItem]:
    return [EvidenceItem(**item) for item in context_pack_payload["evidence"]]


def get_request_id(
    request: Request,
) -> str:
    request_id = getattr(
        request.state,
        "request_id",
        None,
    )

    if isinstance(request_id, str) and request_id:
        return request_id

    return "unknown"


def build_error_response(
    *,
    request: Request,
    status_code: int,
    code: str,
    detail: str,
) -> JSONResponse:
    payload = ApiErrorResponse(
        code=code,
        detail=detail,
        request_id=get_request_id(request),
        path=str(request.url.path),
        method=request.method,
    )

    return JSONResponse(
        status_code=status_code,
        content=payload.model_dump(),
    )


def enrich_health_payload(
    *,
    payload: dict[str, Any],
    startup_state: dict[str, Any],
) -> dict[str, Any]:
    elasticsearch = payload.get(
        "elasticsearch",
        {},
    )

    models = payload.get(
        "models",
        {},
    )

    embedding = models.get(
        "embedding",
        {},
    )

    reranker = models.get(
        "reranker",
        {},
    )

    generator = models.get(
        "generator",
        {},
    )

    checks = {
        "elasticsearch_ping": (elasticsearch.get("ping") is True),
        "elasticsearch_green_or_yellow": (
            elasticsearch.get("status")
            in {
                "green",
                "yellow",
            }
        ),
        "embedding_exists": (embedding.get("exists") is True),
        "reranker_artifact_passed": (reranker.get("passed") is True),
        "generator_artifact_passed": (generator.get("passed") is True),
    }

    ready = all(checks.values())

    return {
        **payload,
        "ready": ready,
        "checks": checks,
        "startup": startup_state,
    }


def create_app() -> FastAPI:
    api_settings = ApiSettings()

    configure_api_logging(level=api_settings.log_level)

    logger = logging.getLogger("legal_rag.api")

    service = LegalRagApiService()

    startup_state: dict[str, Any] = {
        "checked": False,
        "ready": False,
        "error": None,
    }

    @asynccontextmanager
    async def lifespan(
        app: FastAPI,
    ) -> AsyncIterator[None]:
        del app

        if api_settings.warmup_on_startup:
            try:
                raw_health = await run_with_timeout(
                    operation="startup_health",
                    func=service.health,
                    timeout_seconds=(api_settings.request_timeout_seconds),
                )

                enriched = enrich_health_payload(
                    payload=raw_health,
                    startup_state=startup_state,
                )

                if api_settings.warmup_reranker:
                    await run_with_timeout(
                        operation="startup_reranker_warmup",
                        func=service.get_reranker,
                        timeout_seconds=(api_settings.request_timeout_seconds),
                    )

                if api_settings.warmup_generator:
                    await run_with_timeout(
                        operation="startup_generator_warmup",
                        func=service.get_generator,
                        timeout_seconds=(api_settings.request_timeout_seconds),
                    )

                startup_state.update(
                    {
                        "checked": True,
                        "ready": enriched["ready"],
                        "error": None,
                    }
                )

                log_api_event(
                    logger,
                    "startup.completed",
                    ready=enriched["ready"],
                    checks=enriched["checks"],
                    environment=api_settings.environment,
                    service_name=api_settings.service_name,
                )

            except Exception as exc:
                startup_state.update(
                    {
                        "checked": True,
                        "ready": False,
                        "error": str(exc),
                    }
                )

                log_api_event(
                    logger,
                    "startup.failed",
                    error=str(exc),
                    environment=api_settings.environment,
                    service_name=api_settings.service_name,
                )

        yield

        log_api_event(
            logger,
            "shutdown.completed",
            environment=api_settings.environment,
            service_name=api_settings.service_name,
        )

    app = FastAPI(
        title="Legal RAG Assistant",
        version="0.9.1",
        description="本地法律领域 RAG 智能问答服务",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())

        request.state.request_id = request_id

        started = time.perf_counter()

        try:
            response = await call_next(request)

        except Exception as exc:
            duration_ms = round(
                (time.perf_counter() - started) * 1000,
                3,
            )

            log_api_event(
                logger,
                "request.failed",
                request_id=request_id,
                method=request.method,
                path=str(request.url.path),
                duration_ms=duration_ms,
                error=str(exc),
            )

            raise

        duration_ms = round(
            (time.perf_counter() - started) * 1000,
            3,
        )

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-ms"] = str(duration_ms)

        log_api_event(
            logger,
            "request.completed",
            request_id=request_id,
            method=request.method,
            path=str(request.url.path),
            status_code=response.status_code,
            duration_ms=duration_ms,
        )

        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return build_error_response(
            request=request,
            status_code=422,
            code="validation_error",
            detail=str(exc),
        )

    @app.exception_handler(HTTPException)
    async def http_exception_handler(
        request: Request,
        exc: HTTPException,
    ) -> JSONResponse:
        return build_error_response(
            request=request,
            status_code=exc.status_code,
            code="http_error",
            detail=str(exc.detail),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        return build_error_response(
            request=request,
            status_code=500,
            code="internal_error",
            detail=str(exc),
        )

    @app.get("/")
    async def root() -> dict[str, str]:
        return {
            "name": "Legal RAG Assistant",
            "status": "running",
        }

    @app.get(
        "/health",
        response_model=HealthResponse,
    )
    async def health() -> HealthResponse:
        raw_payload = await run_with_timeout(
            operation="health",
            func=service.health,
            timeout_seconds=api_settings.request_timeout_seconds,
        )

        payload = enrich_health_payload(
            payload=raw_payload,
            startup_state=startup_state,
        )

        return HealthResponse(**payload)

    @app.get(
        "/ready",
        response_model=HealthResponse,
    )
    async def ready() -> HealthResponse:
        raw_payload = await run_with_timeout(
            operation="ready",
            func=service.health,
            timeout_seconds=api_settings.request_timeout_seconds,
        )

        payload = enrich_health_payload(
            payload=raw_payload,
            startup_state=startup_state,
        )

        if not payload["ready"]:
            raise HTTPException(
                status_code=503,
                detail="service not ready",
            )

        return HealthResponse(**payload)

    @app.post(
        "/search",
        response_model=SearchResponse,
    )
    async def search(
        request: SearchRequest,
    ) -> SearchResponse:
        try:
            result = await run_with_timeout(
                operation="search",
                func=lambda: service.search(
                    query=request.query,
                    partition=request.partition,
                    statuses=tuple(request.statuses),
                ),
                timeout_seconds=(api_settings.request_timeout_seconds),
            )

            context_payload = result.context_pack.to_dict()

            evidence = evidence_items_from_context_pack(context_payload)

            return SearchResponse(
                query=result.query,
                retrieval_query=result.retrieval_query,
                partition=result.partition,
                statuses=list(result.statuses),
                query_route=QueryRoutePayload(**result.query_route.to_dict()),
                retrieved_document_count=len(result.retrieved_documents),
                reranked_document_count=len(result.reranked_documents),
                context_evidence_count=len(evidence),
                evidence=evidence,
                passed=bool(evidence),
            )

        except ApiPipelineError as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc),
            ) from exc

    @app.post(
        "/answer",
        response_model=AnswerResponse,
    )
    async def answer(
        request: AnswerRequest,
    ) -> AnswerResponse:
        try:
            result = await run_with_timeout(
                operation="answer",
                func=lambda: service.answer(
                    query=request.query,
                    partition=request.partition,
                    statuses=tuple(request.statuses),
                ),
                timeout_seconds=(api_settings.request_timeout_seconds),
            )

            if result.search_result is None:
                evidence: list[EvidenceItem] = []
                retrieved_document_count = 0
                reranked_document_count = 0
                context_evidence_count = 0

            else:
                context_payload = result.search_result.context_pack.to_dict()

                evidence = evidence_items_from_context_pack(context_payload)

                retrieved_document_count = len(result.search_result.retrieved_documents)

                reranked_document_count = len(result.search_result.reranked_documents)

                context_evidence_count = len(evidence)

            citation_validation = (
                CitationValidationPayload(**result.safe_answer.citation_validation.to_dict())
                if result.safe_answer.citation_validation is not None
                else None
            )

            return AnswerResponse(
                query=result.query,
                retrieval_query=result.retrieval_query,
                partition=result.partition,
                statuses=list(result.statuses),
                query_route=QueryRoutePayload(**result.query_route.to_dict()),
                status=result.safe_answer.status,
                final_answer=result.safe_answer.final_answer,
                refusal_reason=result.safe_answer.refusal_reason,
                retrieved_document_count=retrieved_document_count,
                reranked_document_count=reranked_document_count,
                context_evidence_count=context_evidence_count,
                evidence=evidence,
                citation_validation=citation_validation,
                disclaimer_present=result.safe_answer.disclaimer_present,
                passed=result.safe_answer.passed,
            )

        except ApiPipelineError as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc),
            ) from exc

    @app.post("/chat", response_model=ChatResponse)
    async def chat_endpoint(
        request: ChatRequest,
    ) -> ChatResponse:
        try:
            result = await run_blocking(
                service.chat,
                conversation_id=request.conversation_id,
                query=request.query,
                partition=request.partition,
                statuses=tuple(request.statuses),
            )

            answer_result = result.answer_result

            if answer_result.search_result is None:
                evidence = []
                retrieved_document_count = 0
                reranked_document_count = 0
                context_evidence_count = 0
            else:
                context_payload = answer_result.search_result.context_pack.to_dict()
                evidence = [EvidenceItem(**item) for item in context_payload["evidence"]]
                retrieved_document_count = len(answer_result.search_result.retrieved_documents)
                reranked_document_count = len(answer_result.search_result.reranked_documents)
                context_evidence_count = len(evidence)

            citation_validation = None

            if answer_result.safe_answer.citation_validation is not None:
                citation_validation = CitationValidationPayload(
                    available_citations=list(
                        answer_result.safe_answer.citation_validation.available_citations
                    ),
                    used_citations=list(
                        answer_result.safe_answer.citation_validation.used_citations
                    ),
                    invalid_citations=list(
                        answer_result.safe_answer.citation_validation.invalid_citations
                    ),
                    passed=answer_result.safe_answer.citation_validation.passed,
                )

            return ChatResponse(
                conversation_id=result.conversation_id,
                turn_id=result.turn.turn_id,
                user_query=result.turn.user_query,
                standalone_query=result.turn.standalone_query,
                conversation_rewrite=ConversationRewritePayload(**result.rewrite_result.to_dict()),
                recent_turn_count=result.recent_turn_count,
                query=answer_result.query,
                retrieval_query=answer_result.retrieval_query,
                partition=answer_result.partition,
                statuses=list(answer_result.statuses),
                query_route=QueryRoutePayload(**answer_result.query_route.to_dict()),
                status=answer_result.safe_answer.status,
                final_answer=answer_result.safe_answer.final_answer,
                refusal_reason=answer_result.safe_answer.refusal_reason,
                retrieved_document_count=retrieved_document_count,
                reranked_document_count=reranked_document_count,
                context_evidence_count=context_evidence_count,
                evidence=evidence,
                citation_validation=citation_validation,
                disclaimer_present=answer_result.safe_answer.disclaimer_present,
                passed=answer_result.safe_answer.passed,
            )

        except ApiPipelineError as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc),
            ) from exc

    return app


app = create_app()


_T = TypeVar("_T")


async def run_blocking(
    func: Callable[..., _T],
    *args: Any,
    **kwargs: Any,
) -> _T:
    return await asyncio.to_thread(
        func,
        *args,
        **kwargs,
    )
