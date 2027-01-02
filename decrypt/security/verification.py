"""
Cryptographic Webhook Signature Verification and API Authentication for DeCrypt.
"""

import os
import hmac
import hashlib
import base64
import json
import time
from typing import Dict, Optional
import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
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


def _b64url_decode(segment: str) -> bytes:
    """Decodes an unpadded Base64URL string cleanly."""
    padded = segment + "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def verify_plaid_webhook(
    headers: Dict[str, str],
    body_bytes: bytes,
    client_id: Optional[str] = None,
    secret: Optional[str] = None,
    base_url: str = "https://sandbox.plaid.com",
    max_age_seconds: int = 300,
    now_ts: Optional[float] = None,
) -> bool:
    """
    Verifies Plaid webhook authenticity using Plaid's documented ES256 JWT method:
      1. Requires configured Plaid credentials (`client_id` and `secret`).
      2. Extracts the JWT from `Plaid-Verification` and requires header `alg == "ES256"` and `kid`.
      3. Fetches the JWK public key by `kid` via POST `{base_url}/webhook_verification_key/get`.
      4. Verifies the ES256 ECDSA-SHA256 JWS signature over `header.payload`.
      5. Rejects tokens whose `iat` claim is older than `max_age_seconds` (default 5 minutes).
      6. Compares SHA-256 hex digest of `body_bytes` against `request_body_sha256` with `hmac.compare_digest`.
    """
    if not client_id or not secret:
        return False

    lower_headers = {str(k).lower(): v for k, v in headers.items()}
    token = lower_headers.get("plaid-verification")
    if not token or not isinstance(token, str):
        return False

    parts = token.strip().split(".")
    if len(parts) != 3 or any(not p for p in parts):
        return False
    header_b64, payload_b64, sig_b64 = parts

    try:
        jwt_header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        jwt_claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        raw_sig = _b64url_decode(sig_b64)
    except Exception:
        return False

    if not isinstance(jwt_header, dict) or not isinstance(jwt_claims, dict):
        return False
    if jwt_header.get("alg") != "ES256":
        return False

    kid = jwt_header.get("kid")
    if not kid or not isinstance(kid, str):
        return False

    # ES256 raw signature is 64 bytes (32-byte r || 32-byte s)
    if len(raw_sig) != 64:
        return False

    # Fetch public verification JWK from Plaid by key_id
    key_url = f"{base_url.rstrip('/')}/webhook_verification_key/get"
    try:
        resp = httpx.post(
            key_url,
            json={"client_id": client_id, "secret": secret, "key_id": kid},
            timeout=10.0,
        )
        if getattr(resp, "status_code", 500) != 200:
            return False
        key_payload = resp.json()
    except Exception:
        return False

    jwk = key_payload.get("key") if isinstance(key_payload, dict) else None
    if not isinstance(jwk, dict):
        return False

    current_time = float(now_ts) if now_ts is not None else time.time()

    expired_at = jwk.get("expired_at")
    if expired_at is not None:
        try:
            if float(expired_at) <= current_time:
                return False
        except (TypeError, ValueError):
            return False

    if jwk.get("kty") != "EC" or jwk.get("crv") != "P-256":
        return False
    if jwk.get("alg") is not None and jwk.get("alg") != "ES256":
        return False
    if jwk.get("kid") is not None and jwk.get("kid") != kid:
        return False

    x_b64 = jwk.get("x")
    y_b64 = jwk.get("y")
    if not isinstance(x_b64, str) or not isinstance(y_b64, str):
        return False

    try:
        x_bytes = _b64url_decode(x_b64)
        y_bytes = _b64url_decode(y_b64)
        if len(x_bytes) != 32 or len(y_bytes) != 32:
            return False
        pub_numbers = ec.EllipticCurvePublicNumbers(
            int.from_bytes(x_bytes, "big"),
            int.from_bytes(y_bytes, "big"),
            ec.SECP256R1(),
        )
        public_key = pub_numbers.public_key()
        r_val = int.from_bytes(raw_sig[:32], "big")
        s_val = int.from_bytes(raw_sig[32:], "big")
        der_sig = encode_dss_signature(r_val, s_val)
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        public_key.verify(der_sig, signing_input, ec.ECDSA(hashes.SHA256()))
    except (InvalidSignature, ValueError, TypeError):
        return False

    # Validate issued-at timestamp (reject if > 5 minutes old or absurdly future-dated)
    iat = jwt_claims.get("iat")
    if isinstance(iat, bool) or not isinstance(iat, (int, float)):
        return False
    age = current_time - float(iat)
    if age > float(max_age_seconds) or age < -60.0:
        return False

    # Compare SHA-256 of raw body against request_body_sha256
    claimed_sha = jwt_claims.get("request_body_sha256")
    if not isinstance(claimed_sha, str) or not claimed_sha:
        return False
    actual_sha = hashlib.sha256(body_bytes).hexdigest()
    return hmac.compare_digest(actual_sha.lower(), claimed_sha.strip().lower())
