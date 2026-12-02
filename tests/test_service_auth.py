"""Security tests for Express-to-FastAPI X-FinSight-Service-Auth enforcement."""

from __future__ import annotations

import logging
import time
from types import SimpleNamespace

from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
import jwt
import pytest

import src.api.dependencies.auth as auth
import src.api.dependencies.service_auth as service_auth
from src.api.main import create_app
from src.api.services import chat_service, identity_service
from src.chains.rag_chain import RAGResponse, SourceReference
from src.config import settings


_SUPABASE_URL = "https://project.example.supabase.co"
_ISSUER = f"{_SUPABASE_URL}/auth/v1"
_AUTH_USER_ID = "13f6e5bc-22a9-4e8b-8c5a-d5d363c3ec47"
# Mocked 64-character test secret only.
_MOCK_SECRET_64 = "a9b8c7d6e5f40312a9b8c7d6e5f40312a9b8c7d6e5f40312a9b8c7d6e5f40312"
_WRONG_SECRET_64 = "f0e1d2c3b4a59687f0e1d2c3b4a59687f0e1d2c3b4a59687f0e1d2c3b4a59687"


@pytest.fixture
def client():
    app = create_app(resources_factory=lambda: {"customer": object()})
    with TestClient(app) as test_client:
        yield test_client


def _configure_valid_jwt(monkeypatch) -> str:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_key = private_key.public_key()

    monkeypatch.setattr(settings, "SUPABASE_URL", _SUPABASE_URL)
    monkeypatch.setattr(settings, "SUPABASE_SERVICE_ROLE_KEY", "sb_secret_test")
    monkeypatch.setattr(settings, "SUPABASE_JWT_AUDIENCE", "authenticated")
    monkeypatch.setattr(
        auth,
        "_get_jwks_client",
        lambda _url: SimpleNamespace(
            get_signing_key_from_jwt=lambda _tok: SimpleNamespace(key=public_key)
        ),
    )
    monkeypatch.setattr(
        identity_service.httpx,
        "get",
        lambda *_a, **_kw: SimpleNamespace(
            status_code=200,
            json=lambda: [
                {
                    "id": _AUTH_USER_ID,
                    "role": "Customer",
                    "account_status": "active",
                    "customer_id": "CUST-1032",
                }
            ],
        ),
    )

    now = int(time.time())
    return jwt.encode(
        {
            "sub": _AUTH_USER_ID,
            "aud": "authenticated",
            "iss": _ISSUER,
            "iat": now,
            "exp": now + 300,
        },
        private_key,
        algorithm="RS256",
        headers={"kid": "test-key"},
    )


def _stub_rag_ok(monkeypatch) -> None:
    monkeypatch.setattr(
        chat_service,
        "answer_question",
        lambda msg, role, col: RAGResponse(
            answer="Grounded policy answer.",
            sources=[SourceReference(source="policy.pdf", page_number=1)],
            role=role,
            retrieved_count=1,
        ),
    )


def test_valid_service_header_and_valid_jwt_access_chat(client, monkeypatch):
    token = _configure_valid_jwt(monkeypatch)
    monkeypatch.setattr(settings, "EXPRESS_SERVICE_SECRET", _MOCK_SECRET_64)
    _stub_rag_ok(monkeypatch)

    resp = client.post(
        "/api/v1/chat",
        headers={
            "Authorization": f"Bearer {token}",
            "X-FinSight-Service-Auth": _MOCK_SECRET_64,
        },
        json={"message": "What is the policy?"},
    )

    assert resp.status_code == 200
    assert resp.json()["success"] is True
    assert resp.json()["answer"] == "Grounded policy answer."
    assert _MOCK_SECRET_64 not in resp.text


def test_missing_incorrect_and_empty_service_header_return_401(client, monkeypatch):
    token = _configure_valid_jwt(monkeypatch)
    monkeypatch.setattr(settings, "EXPRESS_SERVICE_SECRET", _MOCK_SECRET_64)

    missing = client.post(
        "/api/v1/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"message": "Hello"},
    )
    assert missing.status_code == 401
    assert _MOCK_SECRET_64 not in missing.text

    incorrect = client.post(
        "/api/v1/chat",
        headers={
            "Authorization": f"Bearer {token}",
            "X-FinSight-Service-Auth": _WRONG_SECRET_64,
        },
        json={"message": "Hello"},
    )
    assert incorrect.status_code == 401
    assert _MOCK_SECRET_64 not in incorrect.text
    assert _WRONG_SECRET_64 not in incorrect.text

    empty = client.post(
        "/api/v1/chat",
        headers={
            "Authorization": f"Bearer {token}",
            "X-FinSight-Service-Auth": "   ",
        },
        json={"message": "Hello"},
    )
    assert empty.status_code == 401
    assert _MOCK_SECRET_64 not in empty.text


@pytest.mark.parametrize(
    "bad_env_secret",
    [
        None,
        "",
        "   ",
        "short-secret-under-32-chars",
        "changeme-placeholder-secret-value-1234567890",
        "replace_me_with_real_32_byte_secret_value_1234",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    ],
)
def test_missing_empty_placeholder_or_short_env_secret_fails_closed_503(
    client,
    monkeypatch,
    bad_env_secret,
):
    token = _configure_valid_jwt(monkeypatch)
    monkeypatch.setattr(settings, "EXPRESS_SERVICE_SECRET", bad_env_secret)

    resp = client.post(
        "/api/v1/chat",
        headers={
            "Authorization": f"Bearer {token}",
            "X-FinSight-Service-Auth": _MOCK_SECRET_64,
        },
        json={"message": "Hello"},
    )
    assert resp.status_code == 503
    if isinstance(bad_env_secret, str) and bad_env_secret.strip():
        assert bad_env_secret.strip() not in resp.text


def test_secrets_compare_digest_is_used(client, monkeypatch):
    token = _configure_valid_jwt(monkeypatch)
    monkeypatch.setattr(settings, "EXPRESS_SERVICE_SECRET", _MOCK_SECRET_64)
    _stub_rag_ok(monkeypatch)

    calls: list[tuple[object, object]] = []
    real_compare = service_auth.secrets.compare_digest

    def _spy_compare(a, b):
        calls.append((a, b))
        return real_compare(a, b)

    monkeypatch.setattr(service_auth.secrets, "compare_digest", _spy_compare)

    resp = client.post(
        "/api/v1/chat",
        headers={
            "Authorization": f"Bearer {token}",
            "X-FinSight-Service-Auth": _MOCK_SECRET_64,
        },
        json={"message": "Hello"},
    )
    assert resp.status_code == 200
    assert calls == [(_MOCK_SECRET_64, _MOCK_SECRET_64)]


def test_secret_does_not_appear_in_captured_logs(client, monkeypatch, caplog):
    token = _configure_valid_jwt(monkeypatch)
    monkeypatch.setattr(settings, "EXPRESS_SERVICE_SECRET", _MOCK_SECRET_64)

    with caplog.at_level(logging.DEBUG):
        client.post(
            "/api/v1/chat",
            headers={
                "Authorization": f"Bearer {token}",
                "X-FinSight-Service-Auth": _WRONG_SECRET_64,
            },
            json={"message": "Hello"},
        )
        client.post(
            "/api/v1/chat",
            headers={
                "Authorization": f"Bearer {token}",
                "X-FinSight-Service-Auth": _MOCK_SECRET_64,
            },
            json={"message": "Hello"},
        )

    assert _MOCK_SECRET_64 not in caplog.text
    assert _WRONG_SECRET_64 not in caplog.text


def test_health_remains_public_without_service_or_jwt_headers(client, monkeypatch):
    monkeypatch.setattr(settings, "EXPRESS_SERVICE_SECRET", None)
    resp = client.get("/health")
    assert resp.status_code == 200


def test_supabase_jwt_remains_required_even_with_valid_service_secret(client, monkeypatch):
    _configure_valid_jwt(monkeypatch)
    monkeypatch.setattr(settings, "EXPRESS_SERVICE_SECRET", _MOCK_SECRET_64)

    no_jwt = client.post(
        "/api/v1/chat",
        headers={"X-FinSight-Service-Auth": _MOCK_SECRET_64},
        json={"message": "Hello"},
    )
    assert no_jwt.status_code == 401

    bad_jwt = client.post(
        "/api/v1/chat",
        headers={
            "Authorization": "Bearer not-a-valid-jwt",
            "X-FinSight-Service-Auth": _MOCK_SECRET_64,
        },
        json={"message": "Hello"},
    )
    assert bad_jwt.status_code == 401
