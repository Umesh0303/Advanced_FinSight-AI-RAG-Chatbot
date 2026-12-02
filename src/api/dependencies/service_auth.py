"""Service-to-service authentication for Express-to-FastAPI requests."""

from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, status

from src.config import settings


SERVICE_AUTH_HEADER = "X-FinSight-Service-Auth"
MIN_SERVICE_SECRET_LENGTH = 32

_PLACEHOLDER_EXACT = frozenset({
    "changeme",
    "change-me",
    "change_me",
    "placeholder",
    "secret",
    "test",
    "test-secret",
    "express-service-secret",
    "express_service_secret",
    "your-secret-here",
    "your_secret_here",
    "replace-me",
    "replace_me",
    "todo",
})

_PLACEHOLDER_SUBSTRINGS = (
    "changeme",
    "change-me",
    "change_me",
    "placeholder",
    "replace-me",
    "replace_me",
    "your-secret",
    "your_secret",
    "<secret",
    "<express",
)


def _is_valid_server_secret(secret: object) -> bool:
    if not isinstance(secret, str):
        return False
    cleaned = secret.strip()
    if len(cleaned) < MIN_SERVICE_SECRET_LENGTH:
        return False
    lowered = cleaned.lower()
    if lowered in _PLACEHOLDER_EXACT:
        return False
    if any(marker in lowered for marker in _PLACEHOLDER_SUBSTRINGS):
        return False
    if len(set(cleaned)) < 4:
        return False
    return True


def verify_express_service_auth(
    x_finsight_service_auth: str | None = Header(
        default=None,
        alias=SERVICE_AUTH_HEADER,
    ),
) -> None:
    """Enforce X-FinSight-Service-Auth against EXPRESS_SERVICE_SECRET.

    Fails closed with HTTP 503 if server configuration is missing/invalid, and
    returns HTTP 401 if the request header is missing, empty, or incorrect.
    """

    expected = settings.EXPRESS_SERVICE_SECRET
    if not _is_valid_server_secret(expected):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service authentication is not configured.",
        )

    if not isinstance(x_finsight_service_auth, str) or not x_finsight_service_auth.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid service authentication.",
        )

    if not secrets.compare_digest(
        x_finsight_service_auth.strip(),
        expected.strip(),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid service authentication.",
        )
