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


def test_alchemy_webhook_endpoint(client):
    """Test /webhooks/alchemy with mock transfer payload."""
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
    r = client.post("/webhooks/alchemy", json=payload)
    assert r.status_code == 200
    assert r.json()["transfers_processed"] == 1


def test_plaid_webhook_endpoint(client):
    """Test /webhooks/plaid handling."""
    payload = {
        "webhook_type": "TRANSACTIONS",
        "webhook_code": "SYNC_UPDATES_AVAILABLE",
        "item_id": "item_sandbox_test_id",
        "initial_update_complete": True,
        "historical_update_complete": True
    }
    r = client.post("/webhooks/plaid", json=payload)
    assert r.status_code == 200
    assert r.json()["webhook_code"] == "SYNC_UPDATES_AVAILABLE"
