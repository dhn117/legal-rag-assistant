from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any


def configure_api_logging(
    *,
    level: str,
) -> None:
    numeric_level = getattr(
        logging,
        level.upper(),
        logging.INFO,
    )

    logging.basicConfig(
        level=numeric_level,
        format="%(message)s",
    )


def log_api_event(
    logger: logging.Logger,
    event: str,
    **fields: Any,
) -> None:
    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "event": event,
        **fields,
    }

    logger.info(
        json.dumps(
            payload,
            ensure_ascii=False,
            default=str,
        )
    )
