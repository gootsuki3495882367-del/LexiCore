import pytest
from backend.auth.jwt_handler import hash_password, verify_password

def test_hash_password_format():
    password = "mysecretpassword"
    hashed = hash_password(password)

    # Check format salt$hash
    assert "$" in hashed
    parts = hashed.split("$")
    assert len(parts) == 2

    salt, p_hash = parts
    # Ensure they are valid hex strings
    assert len(salt) == 64  # 32 bytes hex encoded
    assert len(p_hash) == 64  # sha256 output is 32 bytes hex encoded

def test_verify_password_success():
    password = "mysecretpassword"
    hashed = hash_password(password)
    assert verify_password(password, hashed) is True

def test_verify_password_failure():
    password = "mysecretpassword"
    wrong_password = "wrongpassword"
    hashed = hash_password(password)
    assert verify_password(wrong_password, hashed) is False

def test_verify_password_invalid_hash_format():
    password = "mysecretpassword"
    assert verify_password(password, "invalidhash") is False
    assert verify_password(password, "$") is False

def test_hash_password_unique_salts():
    password = "mysecretpassword"
    hash1 = hash_password(password)
    hash2 = hash_password(password)
    assert hash1 != hash2
