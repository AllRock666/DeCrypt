"""
Cryptographic Webhook Signature Verification and API Authentication for DeCrypt.
"""

import os
import hmac
import hashlib
from typing import Dict, Optional
from fastapi import Header, HTTPException, Security
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def is_auth_configured() -> bool:
    """
    Checks if API authentication is explicitly configured via DECRYPT_API_KEY
    or if development mode is explicitly enabled via DECRYPT_DEV_MODE=1.
    """
    if os.getenv("DECRYPT_API_KEY"):
        return True
    dev_mode = os.getenv("DECRYPT_DEV_MODE", "0").strip().lower()
    return dev_mode in ["1", "true", "yes"]


def get_configured_api_key() -> Optional[str]:
    """
    Retrieves the expected API key. Returns None if unconfigured.
    """
    api_key = os.getenv("DECRYPT_API_KEY")
    if api_key:
        return api_key.strip()
    dev_mode = os.getenv("DECRYPT_DEV_MODE", "0").strip().lower()
    if dev_mode in ["1", "true", "yes"]:
        return "decrypt-dev-key"
    return None


def verify_api_key(
    x_api_key: Optional[str] = Security(api_key_header),
    authorization: Optional[str] = Header(None)
) -> str:
    """
    Authenticates protected API requests using an API Key.
    Fails closed: requires DECRYPT_API_KEY in environment or DECRYPT_DEV_MODE=1.
    Accepts:
      - 'X-API-Key: <key>'
      - 'Authorization: Bearer <key>'
    """
    expected_key = get_configured_api_key()
    if not expected_key:
        raise HTTPException(
            status_code=500,
            detail="API authentication unconfigured: DECRYPT_API_KEY is not set and DECRYPT_DEV_MODE is not enabled."
        )

    token = None
    if x_api_key:
        token = x_api_key.strip()
    elif authorization:
        parts = authorization.strip().split()
        if len(parts) == 2 and parts[0].lower() in ["bearer", "token", "apikey"]:
            token = parts[1]
        elif len(parts) == 1:
            token = parts[0]

    if not token or not hmac.compare_digest(token.encode("utf-8"), expected_key.encode("utf-8")):
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key. Provide 'X-API-Key' or 'Authorization: Bearer <key>' header."
        )
    return token


def verify_alchemy_signature(body_bytes: bytes, signature_header: Optional[str], signing_key: Optional[str]) -> bool:
    """
    Verifies Alchemy address activity webhook signature (HMAC-SHA256).
    Header: `x-alchemy-signature`
    """
    if not signing_key or not signature_header:
        return False

    computed = hmac.new(
        signing_key.encode("utf-8"),
        body_bytes,
        hashlib.sha256
    ).hexdigest()

    return hmac.compare_digest(computed.lower(), signature_header.lower())


def verify_plaid_webhook(
    headers: Dict[str, str],
    body_bytes: bytes,
    expected_token: Optional[str] = None
) -> bool:
    """
    Verifies Plaid webhook authenticity via HMAC-SHA256 cryptographic signature check.
    Fails closed when no secret is configured or when the signature is missing or invalid.
    Checks `X-Plaid-Signature` or `Plaid-Verification` (case-insensitive) for a hex
    HMAC-SHA256 digest (optionally prefixed with `sha256=`) computed over `body_bytes`.
    """
    if not expected_token:
        return False

    lower_headers = {str(k).lower(): v for k, v in headers.items()}
    sig_header = lower_headers.get("x-plaid-signature") or lower_headers.get("plaid-verification")
    if not sig_header:
        return False

    candidate = sig_header.strip()
    if candidate.lower().startswith("sha256="):
        candidate = candidate[7:].strip()

    computed = hmac.new(
        expected_token.encode("utf-8"),
        body_bytes,
        hashlib.sha256
    ).hexdigest()

    return hmac.compare_digest(computed.lower(), candidate.lower())
