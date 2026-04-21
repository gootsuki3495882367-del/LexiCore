"""
LexiCore Auth Routes
---------------------
Authentication API endpoints: login, register, and user profile.
"""

from fastapi import APIRouter, HTTPException, Depends, status
from pydantic import BaseModel
from .jwt_handler import create_access_token
from .models import user_store
from .dependencies import get_current_user, require_admin

router = APIRouter(prefix="/v1/auth", tags=["Authentication"])


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------
class LoginRequest(BaseModel):
    username: str
    password: str


class RegisterRequest(BaseModel):
    username: str
    password: str
    display_name: str = ""


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: dict


class UserProfile(BaseModel):
    username: str
    role: str
    display_name: str
    created_at: str
    is_active: bool


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@router.post("/login", response_model=TokenResponse)
async def login(request: LoginRequest):
    """
    Authenticate with username and password.
    Returns a JWT access token valid for 24 hours.
    
    Default admin credentials: admin / lexicore2024
    """
    user = user_store.authenticate(request.username, request.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="用户名或密码错误。",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(data={
        "sub": user["username"],
        "role": user.get("role", "user")
    })

    return TokenResponse(
        access_token=token,
        user=user
    )


@router.post("/register", response_model=TokenResponse, status_code=201)
async def register(request: RegisterRequest):
    """
    Register a new user account.
    Username must be >= 3 chars, password >= 6 chars.
    """
    try:
        user = user_store.create_user(
            username=request.username,
            password=request.password,
            display_name=request.display_name
        )
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )

    token = create_access_token(data={
        "sub": user["username"],
        "role": user.get("role", "user")
    })

    return TokenResponse(
        access_token=token,
        user=user
    )


@router.get("/me", response_model=UserProfile)
async def get_profile(current_user: dict = Depends(get_current_user)):
    """Get the current user's profile. Requires authentication."""
    return UserProfile(**current_user)


@router.get("/users", response_model=list[UserProfile])
async def list_users(admin: dict = Depends(require_admin)):
    """List all users. Requires admin role."""
    users = user_store.list_users()
    return [UserProfile(**u) for u in users]

# ---------------------------------------------------------------------------
# Workspace Endpoints
# ---------------------------------------------------------------------------
workspace_store = {}

@router.post("/workspace")
async def save_workspace(data: dict, current_user: dict = Depends(get_current_user)):
    username = current_user["username"]
    if username not in workspace_store:
        workspace_store[username] = []

    workspace_store[username].append(data)
    return {"status": "success", "message": "Workspace saved"}

@router.get("/workspaces")
async def get_workspaces(current_user: dict = Depends(get_current_user)):
    username = current_user["username"]
    return {"workspaces": workspace_store.get(username, [])}
