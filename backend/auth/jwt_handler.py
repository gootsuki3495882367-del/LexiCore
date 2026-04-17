"""
LexiCore JWT Authentication Handler
-------------------------------------
Handles JWT token creation, validation, and password hashing.
Uses PyJWT for token operations and bcrypt for password security.
Tokens are signed with a configurable secret key and have a 24-hour expiry.
"""

import os
import hashlib
import hmac
import time
import json
import base64
import secrets
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger("LexiCore.Auth")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SECRET_KEY = os.getenv("LEXICORE_JWT_SECRET", secrets.token_hex(32))
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_HOURS = 24


# ---------------------------------------------------------------------------
# Password Hashing (stdlib-only, no bcrypt dependency required)
# ---------------------------------------------------------------------------
def _generate_salt(length: int = 32) -> str:
    """Generate a cryptographically secure random salt."""
    return secrets.token_hex(length)


def hash_password(password: str) -> str:
    """
    Hash a password using PBKDF2-HMAC-SHA256 with a random salt.
    Returns a string in the format: salt$hash
    """
    salt = _generate_salt()
    pw_hash = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode('utf-8'),
        salt.encode('utf-8'),
        iterations=100_000
    )
    return f"{salt}${pw_hash.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored salt$hash string."""
    try:
        salt, expected_hash = stored_hash.split('$', 1)
        pw_hash = hashlib.pbkdf2_hmac(
            'sha256',
            password.encode('utf-8'),
            salt.encode('utf-8'),
            iterations=100_000
        )
        return hmac.compare_digest(pw_hash.hex(), expected_hash)
    except (ValueError, AttributeError):
        return False


# ---------------------------------------------------------------------------
# JWT Token Operations (stdlib-only implementation)
# ---------------------------------------------------------------------------
def _base64url_encode(data: bytes) -> str:
    """Base64url encode without padding."""
    return base64.urlsafe_b64encode(data).rstrip(b'=').decode('utf-8')


def _base64url_decode(data: str) -> bytes:
    """Base64url decode with padding restoration."""
    padding = 4 - len(data) % 4
    if padding != 4:
        data += '=' * padding
    return base64.urlsafe_b64decode(data)


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """
    Create a JWT access token.
    
    Args:
        data: Payload data (must include 'sub' for subject/username)
        expires_delta: Optional custom expiration time
    
    Returns:
        Encoded JWT token string
    """
    to_encode = data.copy()
    expire = datetime.now(timezone.utc) + (expires_delta or timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS))
    to_encode.update({
        "exp": int(expire.timestamp()),
        "iat": int(datetime.now(timezone.utc).timestamp()),
        "iss": "LexiCore"
    })

    # Header
    header = {"alg": ALGORITHM, "typ": "JWT"}
    header_b64 = _base64url_encode(json.dumps(header, separators=(',', ':')).encode())
    
    # Payload
    payload_b64 = _base64url_encode(json.dumps(to_encode, separators=(',', ':')).encode())
    
    # Signature
    message = f"{header_b64}.{payload_b64}"
    signature = hmac.new(
        SECRET_KEY.encode('utf-8'),
        message.encode('utf-8'),
        hashlib.sha256
    ).digest()
    signature_b64 = _base64url_encode(signature)

    token = f"{header_b64}.{payload_b64}.{signature_b64}"
    logger.info(f"Token created for user: {data.get('sub', 'unknown')}")
    return token


def decode_access_token(token: str) -> Optional[dict]:
    """
    Decode and validate a JWT access token.
    
    Returns:
        Decoded payload dict if valid, None if invalid or expired
    """
    try:
        parts = token.split('.')
        if len(parts) != 3:
            return None
        
        header_b64, payload_b64, signature_b64 = parts
        
        # Verify signature
        message = f"{header_b64}.{payload_b64}"
        expected_sig = hmac.new(
            SECRET_KEY.encode('utf-8'),
            message.encode('utf-8'),
            hashlib.sha256
        ).digest()
        actual_sig = _base64url_decode(signature_b64)
        
        if not hmac.compare_digest(expected_sig, actual_sig):
            logger.warning("Token signature verification failed")
            return None
        
        # Decode payload
        payload = json.loads(_base64url_decode(payload_b64))
        
        # Check expiration
        exp = payload.get("exp", 0)
        if datetime.now(timezone.utc).timestamp() > exp:
            logger.warning("Token has expired")
            return None
        
        return payload
    
    except Exception as e:
        logger.error(f"Token decode error: {e}")
        return None
