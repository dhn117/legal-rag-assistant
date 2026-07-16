from fastapi import FastAPI

from legal_rag.api.app import create_app
from legal_rag.api.config import ApiSettings
from legal_rag.api.schemas import (
    AnswerRequest,
    ApiErrorResponse,
    SearchRequest,
)


def test_create_app() -> None:
    app = create_app()

    assert isinstance(app, FastAPI)

    paths = {route.path for route in app.routes}

    assert "/" in paths
    assert "/health" in paths
    assert "/ready" in paths
    assert "/search" in paths
    assert "/answer" in paths


def test_search_request_strips_query() -> None:
    request = SearchRequest(query="  劳动合同试用期最长多久  ")

    assert request.query == "劳动合同试用期最长多久"
    assert request.partition == "current_core"
    assert request.statuses == ["effective"]


def test_answer_request_accepts_supplemental_partition() -> None:
    request = AnswerRequest(
        query="法律问题",
        partition="current_supplemental",
    )

    assert request.partition == "current_supplemental"


def test_api_settings_defaults() -> None:
    settings = ApiSettings()

    assert settings.request_timeout_seconds > 0
    assert settings.log_level in {
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    }


def test_api_error_response() -> None:
    payload = ApiErrorResponse(
        code="validation_error",
        detail="query 不能为空",
        request_id="test-request-id",
        path="/search",
        method="POST",
    )

    assert payload.code == "validation_error"
    assert payload.request_id == "test-request-id"
