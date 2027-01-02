import os
import hmac
import hashlib
from decimal import Decimal
from datetime import datetime, timezone
import pytest
from fastapi.testclient import TestClient

from decrypt.service.app import app
from decrypt.security.verification import is_auth_configured, verify_api_key
from decrypt.domain.schema import (
    UnifiedTransaction,
    TransactionSource,
    NetworkType,
    TransactionType,
    TransactionStatus
)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("DECRYPT_DEV_MODE", "1")
    with TestClient(app) as test_client:
        yield test_client


def test_service_startup_fails_closed_without_auth(monkeypatch):
    """Verify that service startup raises RuntimeError when neither DECRYPT_API_KEY nor DECRYPT_DEV_MODE=1 is set."""
    monkeypatch.delenv("DECRYPT_API_KEY", raising=False)
    monkeypatch.delenv("DECRYPT_DEV_MODE", raising=False)
    assert not is_auth_configured()
    with pytest.raises(RuntimeError) as exc_info:
        with TestClient(app):
            pass
    assert "DECRYPT_API_KEY environment variable is not set" in str(exc_info.value)


def test_service_startup_succeeds_with_explicit_api_key(monkeypatch):
    """Verify service starts successfully when DECRYPT_API_KEY is provided."""
    monkeypatch.delenv("DECRYPT_DEV_MODE", raising=False)
    monkeypatch.setenv("DECRYPT_API_KEY", "super-secret-production-key-12345")
    assert is_auth_configured()
    with TestClient(app) as test_client:
        r = test_client.get("/health")
        assert r.status_code == 200
        # Protected route works with the configured key
        r_auth = test_client.get("/risk", headers={"X-API-Key": "super-secret-production-key-12345"})
        assert r_auth.status_code == 200
        # Protected route rejects wrong key
        r_bad = test_client.get("/risk", headers={"X-API-Key": "wrong-key"})
        assert r_bad.status_code == 401


def test_health_and_metrics_endpoints(client):
    """Test /health and /metrics endpoints."""
    r_health = client.get("/health")
    assert r_health.status_code == 200
    data = r_health.json()
    assert data["database_connected"] is True
    assert "status" in data

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    m_data = r_metrics.json()
    assert "transactions_received_total" in m_data
    assert "uptime_seconds" in m_data


import uuid

AUTH_HEADERS = {"X-API-Key": "decrypt-dev-key"}


def test_auth_enforcement_on_protected_endpoints(client):
    """Verify that protected routes including GET /transactions* return 401 when API key is missing or invalid."""
    # 1. Ingest without auth
    r_no_auth = client.post("/transactions/ingest", json={"transaction": {}})
    assert r_no_auth.status_code == 401
    assert "Invalid or missing API key" in r_no_auth.json()["detail"]

    # 2. Ingest with invalid auth
    r_bad_auth = client.post("/transactions/ingest", json={"transaction": {}}, headers={"X-API-Key": "wrong-secret"})
    assert r_bad_auth.status_code == 401

    # 3. Transaction list & single transaction query without/invalid auth
    r_txs_no_auth = client.get("/transactions")
    assert r_txs_no_auth.status_code == 401
    r_txs_bad_auth = client.get("/transactions", headers={"X-API-Key": "wrong-secret"})
    assert r_txs_bad_auth.status_code == 401

    r_tx_no_auth = client.get("/transactions/tx_missing_001")
    assert r_tx_no_auth.status_code == 401
    r_tx_bad_auth = client.get("/transactions/tx_missing_001", headers={"X-API-Key": "wrong-secret"})
    assert r_tx_bad_auth.status_code == 401

    # 4. Risk query without auth
    r_risk_no_auth = client.get("/risk/user_123")
    assert r_risk_no_auth.status_code == 401

    # 5. High-risk list without auth
    r_list_no_auth = client.get("/risk")
    assert r_list_no_auth.status_code == 401


def test_demo_ui_served_without_leaking_api_key(client):
    """Verify GET / serves the single-page demo UI cleanly without hardcoded keys or browser storage persistence."""
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")
    html = r.text
    assert "Score this wallet" in html
    assert "apiKeyInput" in html
    assert "decrypt-dev-key" not in html
    assert "localStorage" not in html
    assert "sessionStorage" not in html


def test_transaction_ingest_and_query_flow(client):
    """Test full cycle: ingest transaction -> query transaction -> score entity."""
    test_uid = uuid.uuid4().hex[:8]
    test_tx_id = f"tx_api_test_{test_uid}"
    test_entity_id = f"user_api_{test_uid}"

    canonical_tx = {
        "transaction_id": test_tx_id,
        "source": "crypto_bitcoin",
        "network": "bitcoin",
        "entity_id": test_entity_id,
        "transaction_hash": f"bank_ref_{test_uid}",
        "timestamp": "2026-11-06T12:00:00Z",
        "transaction_type": "deposit",
        "amount": "1500.50",
        "asset": "BTC",
        "counterparty": "Employer Direct Deposit",
        "status": "confirmed",
        "metadata": {"test": True}
    }

    # 1. Ingest with valid auth
    r_ingest = client.post("/transactions/ingest", json={"transaction": canonical_tx}, headers=AUTH_HEADERS)
    assert r_ingest.status_code == 200
    ing_data = r_ingest.json()
    assert ing_data["transaction_id"] == test_tx_id
    assert ing_data["is_duplicate"] is False

    # 2. Duplicate detection
    r_dup = client.post("/transactions/ingest", json={"transaction": canonical_tx}, headers=AUTH_HEADERS)
    assert r_dup.status_code == 200
    assert r_dup.json()["is_duplicate"] is True

    # 3. Query transaction by ID (requires API key)
    assert client.get(f"/transactions/{test_tx_id}").status_code == 401
    r_get = client.get(f"/transactions/{test_tx_id}", headers=AUTH_HEADERS)
    assert r_get.status_code == 200
    tx_res = r_get.json()
    assert tx_res["entity_id"] == test_entity_id
    assert float(tx_res["amount"]) == 1500.50

    # 3b. Query transaction list (requires API key)
    assert client.get("/transactions").status_code == 401
    r_list = client.get(f"/transactions?entity_id={test_entity_id}", headers=AUTH_HEADERS)
    assert r_list.status_code == 200
    assert any(item["transaction_id"] == test_tx_id for item in r_list.json())

    # 4. Query entity risk with valid auth
    r_risk = client.get(f"/risk/{test_entity_id}", headers=AUTH_HEADERS)
    assert r_risk.status_code == 200
    risk_data = r_risk.json()
    assert risk_data["seq_length"] == 1
    assert "ensemble_risk_score" in risk_data
    assert "explanation" in risk_data
    assert "disclaimer" in risk_data


def test_alchemy_webhook_endpoint(client, monkeypatch):
    """Verify /webhooks/alchemy fails closed when unconfigured/invalid and accepts valid HMAC."""
    import json

    payload = {
        "event": {
            "activity": [
                {
                    "hash": "0xabc123456789",
                    "fromAddress": "0xSender111",
                    "toAddress": "0xRecipient222",
                    "value": 1.75,
                    "asset": "ETH",
                    "category": "external",
                    "blockNum": "0x123",
                    "blockTimestamp": "2026-11-06T10:00:00.000Z"
                }
            ]
        }
    }
    raw_body = json.dumps(payload).encode("utf-8")

    # 1. Fail closed when signing key is not configured
    monkeypatch.delenv("ALCHEMY_WEBHOOK_SIGNING_KEY", raising=False)
    r_unconfigured = client.post(
        "/webhooks/alchemy",
        content=raw_body,
        headers={"Content-Type": "application/json"}
    )
    assert r_unconfigured.status_code == 503

    # 2. Reject missing or invalid signature when key IS configured
    secret = "alchemy-test-signing-key"
    monkeypatch.setenv("ALCHEMY_WEBHOOK_SIGNING_KEY", secret)
    r_missing_sig = client.post(
        "/webhooks/alchemy",
        content=raw_body,
        headers={"Content-Type": "application/json"}
    )
    assert r_missing_sig.status_code == 401

    r_bad_sig = client.post(
        "/webhooks/alchemy",
        content=raw_body,
        headers={"Content-Type": "application/json", "x-alchemy-signature": "deadbeef"}
    )
    assert r_bad_sig.status_code == 401

    # 3. Accept valid HMAC-SHA256 signature over exact request bytes
    valid_sig = hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    r_ok = client.post(
        "/webhooks/alchemy",
        content=raw_body,
        headers={"Content-Type": "application/json", "x-alchemy-signature": valid_sig}
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["transfers_processed"] == 1


def _b64url_encode(data: bytes) -> str:
    import base64
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _sign_plaid_es256_jwt(private_key, kid: str, claims: dict, alg: str = "ES256") -> str:
    import json
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

    header_b64 = _b64url_encode(
        json.dumps({"alg": alg, "kid": kid, "typ": "JWT"}, separators=(",", ":")).encode("utf-8")
    )
    payload_b64 = _b64url_encode(
        json.dumps(claims, separators=(",", ":")).encode("utf-8")
    )
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    der_sig = private_key.sign(signing_input, ec.ECDSA(hashes.SHA256()))
    r_val, s_val = decode_dss_signature(der_sig)
    raw_sig = r_val.to_bytes(32, "big") + s_val.to_bytes(32, "big")
    return f"{header_b64}.{payload_b64}.{_b64url_encode(raw_sig)}"


def test_plaid_webhook_endpoint(client, monkeypatch):
    """
    Verify /webhooks/plaid enforces Plaid's ES256 JWT verification flow:
      - Rejects missing PLAID_CLIENT_ID / PLAID_SECRET (503)
      - Fetches JWK by kid from /webhook_verification_key/get
      - Requires alg=ES256 and valid ECDSA P-256 signature
      - Rejects stale iat (> 5 minutes old)
      - Rejects body modifications via request_body_sha256
      - Accepts valid signed webhook
    """
    import json
    import time
    from types import SimpleNamespace
    from cryptography.hazmat.primitives.asymmetric import ec

    payload = {
        "webhook_type": "TRANSACTIONS",
        "webhook_code": "SYNC_UPDATES_AVAILABLE",
        "item_id": "item_sandbox_test_id",
        "initial_update_complete": True,
        "historical_update_complete": True,
    }
    raw_body = json.dumps(payload).encode("utf-8")
    body_sha256 = hashlib.sha256(raw_body).hexdigest()

    # Generate ephemeral ES256 keypair and build JWK
    priv_key = ec.generate_private_key(ec.SECP256R1())
    other_priv_key = ec.generate_private_key(ec.SECP256R1())
    pub_nums = priv_key.public_key().public_numbers()
    jwk = {
        "alg": "ES256",
        "crv": "P-256",
        "kty": "EC",
        "use": "sig",
        "kid": "plaid-test-kid-1",
        "expired_at": None,
        "x": _b64url_encode(pub_nums.x.to_bytes(32, "big")),
        "y": _b64url_encode(pub_nums.y.to_bytes(32, "big")),
    }

    key_calls = []

    def fake_httpx_post(url, json=None, timeout=10.0, **kwargs):
        key_calls.append({"url": url, "json": json})
        req_kid = (json or {}).get("key_id")
        if url == "https://sandbox.plaid.com/webhook_verification_key/get" and req_kid == "plaid-test-kid-1":
            return SimpleNamespace(status_code=200, json=lambda: {"key": jwk, "request_id": "req_1"})
        if url == "https://sandbox.plaid.com/webhook_verification_key/get" and req_kid == "expired-kid":
            expired_jwk = {**jwk, "kid": "expired-kid", "expired_at": int(time.time()) - 10}
            return SimpleNamespace(status_code=200, json=lambda: {"key": expired_jwk, "request_id": "req_2"})
        return SimpleNamespace(status_code=404, json=lambda: {"error": "not_found"})

    monkeypatch.setattr("decrypt.security.verification.httpx.post", fake_httpx_post)

    # 1. Missing Plaid credentials -> reject (503)
    monkeypatch.delenv("PLAID_CLIENT_ID", raising=False)
    monkeypatch.delenv("PLAID_SECRET", raising=False)
    now = int(time.time())
    valid_jwt = _sign_plaid_es256_jwt(
        priv_key,
        "plaid-test-kid-1",
        {"iat": now, "request_body_sha256": body_sha256},
    )
    r_no_creds = client.post(
        "/webhooks/plaid",
        content=raw_body,
        headers={"Content-Type": "application/json", "Plaid-Verification": valid_jwt},
    )
    assert r_no_creds.status_code == 503

    # Configure Plaid credentials
    monkeypatch.setenv("PLAID_CLIENT_ID", "test-plaid-client-id")
    monkeypatch.setenv("PLAID_SECRET", "test-plaid-secret")
    monkeypatch.setenv("PLAID_ENV", "sandbox")

    # 2. Missing Plaid-Verification header -> 401
    r_missing = client.post(
        "/webhooks/plaid",
        content=raw_body,
        headers={"Content-Type": "application/json"},
    )
    assert r_missing.status_code == 401

    # 3. Wrong alg (HS256 instead of ES256) -> 401
    hs_jwt = _sign_plaid_es256_jwt(
        priv_key,
        "plaid-test-kid-1",
        {"iat": now, "request_body_sha256": body_sha256},
        alg="HS256",
    )
    r_wrong_alg = client.post(
        "/webhooks/plaid",
        content=raw_body,
        headers={"Content-Type": "application/json", "Plaid-Verification": hs_jwt},
    )
    assert r_wrong_alg.status_code == 401

    # 4. Bad signature (signed with wrong private key) -> 401
    bad_sig_jwt = _sign_plaid_es256_jwt(
        other_priv_key,
        "plaid-test-kid-1",
        {"iat": now, "request_body_sha256": body_sha256},
    )
    r_bad_sig = client.post(
        "/webhooks/plaid",
        content=raw_body,
        headers={"Content-Type": "application/json", "Plaid-Verification": bad_sig_jwt},
    )
    assert r_bad_sig.status_code == 401

    # 5. Stale token (iat > 5 minutes old) -> 401
    old_jwt = _sign_plaid_es256_jwt(
        priv_key,
        "plaid-test-kid-1",
        {"iat": now - 305, "request_body_sha256": body_sha256},
    )
    r_old = client.post(
        "/webhooks/plaid",
        content=raw_body,
        headers={"Content-Type": "application/json", "Plaid-Verification": old_jwt},
    )
    assert r_old.status_code == 401

    # 6. Altered request body (request_body_sha256 mismatch) -> 401
    altered_body = json.dumps({**payload, "item_id": "tampered_item"}).encode("utf-8")
    r_altered = client.post(
        "/webhooks/plaid",
        content=altered_body,
        headers={"Content-Type": "application/json", "Plaid-Verification": valid_jwt},
    )
    assert r_altered.status_code == 401

    # 7. Expired key returned by key endpoint -> 401
    expired_jwt = _sign_plaid_es256_jwt(
        priv_key,
        "expired-kid",
        {"iat": now, "request_body_sha256": body_sha256},
    )
    r_expired_key = client.post(
        "/webhooks/plaid",
        content=raw_body,
        headers={"Content-Type": "application/json", "Plaid-Verification": expired_jwt},
    )
    assert r_expired_key.status_code == 401

    # 8. Valid ES256 JWT + matching SHA-256 + fresh iat -> 200
    key_calls.clear()
    r_ok = client.post(
        "/webhooks/plaid",
        content=raw_body,
        headers={"Content-Type": "application/json", "Plaid-Verification": valid_jwt},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["webhook_code"] == "SYNC_UPDATES_AVAILABLE"
    assert len(key_calls) == 1
    assert key_calls[0]["url"] == "https://sandbox.plaid.com/webhook_verification_key/get"
    assert key_calls[0]["json"] == {
        "client_id": "test-plaid-client-id",
        "secret": "test-plaid-secret",
        "key_id": "plaid-test-kid-1",
    }
