"""
LexiCore Auth Dependencies
---------------------------
FastAPI dependency injection for JWT-based route protection.
"""

import logging
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from .jwt_handler import decode_access_token
from .models import user_store

logger = logging.getLogger("LexiCore.Auth")

# Security scheme for Swagger UI
security_scheme = HTTPBearer(auto_error=False)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security_scheme)
) -> dict:
    """
    FastAPI dependency that extracts and validates the JWT token from the
    Authorization header. Returns the authenticated user dict.
    
    Raises:
        HTTPException 401 if token is missing, invalid, or expired
    """
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="未提供认证凭据。请先登录获取 Token。",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = credentials.credentials
    payload = decode_access_token(token)

    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token 无效或已过期。请重新登录。",
            headers={"WWW-Authenticate": "Bearer"},
        )

    username = payload.get("sub")
    if not username:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token 中缺少用户信息。",
        )

    user = user_store.get_user(username)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="用户不存在或已被禁用。",
        )

    return user


async def get_optional_user(
    credentials: HTTPAuthorizationCredentials = Depends(security_scheme)
) -> dict | None:
    """
    Optional authentication dependency.
    Returns the user if a valid token is provided, None otherwise.
    Used for endpoints that work both with and without auth.
    """
    if credentials is None:
        return None

    try:
        return await get_current_user(credentials)
    except HTTPException:
        return None


async def require_admin(
    current_user: dict = Depends(get_current_user)
) -> dict:
    """
    FastAPI dependency that requires admin role.
    
    Raises:
        HTTPException 403 if user is not an admin
    """
    if current_user.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="需要管理员权限。"
        )
    return current_user
