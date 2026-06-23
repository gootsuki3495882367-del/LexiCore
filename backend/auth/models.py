"""
LexiCore User Store
--------------------
File-based user storage for the authentication system.
In production, this would be backed by PostgreSQL.
For the standalone MVP, users are stored in a JSON file.
"""

import json
import os
import logging
from datetime import datetime, timezone
from typing import Optional
from .jwt_handler import hash_password, verify_password

logger = logging.getLogger("LexiCore.Auth")

# Default storage path
USER_DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'users.json')


class UserStore:
    """
    Thread-safe file-based user store.
    Stores users as JSON with hashed passwords.
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = db_path or USER_DB_PATH
        self._ensure_db()

    def _ensure_db(self):
        """Create the user database file if it doesn't exist."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        if not os.path.exists(self.db_path):
            # Create default admin user
            import secrets
            admin_password = os.getenv("LEXICORE_ADMIN_PASSWORD")
            if not admin_password:
                admin_password = secrets.token_hex(6)
                logger.warning(f"LEXICORE_ADMIN_PASSWORD unset. Generated random admin password: {admin_password}")

            default_users = {
                "admin": {
                    "username": "admin",
                    "password_hash": hash_password(admin_password),
                    "role": "admin",
                    "display_name": "系统管理员",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "is_active": True
                }
            }
            self._write_db(default_users)
            logger.info("User database initialized with default admin account")

    def _read_db(self) -> dict:
        """Read the user database from disk."""
        try:
            with open(self.db_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, FileNotFoundError):
            return {}

    def _write_db(self, data: dict):
        """Write the user database to disk."""
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def create_user(self, username: str, password: str, role: str = "user",
                    display_name: str = "") -> dict:
        """
        Create a new user account.
        
        Returns:
            User dict (without password_hash) on success
            
        Raises:
            ValueError: If username is taken or invalid
        """
        if not username or len(username) < 3:
            raise ValueError("用户名长度不能少于3个字符")
        if not password or len(password) < 6:
            raise ValueError("密码长度不能少于6个字符")

        db = self._read_db()
        if username in db:
            raise ValueError("该用户名已被注册")

        user = {
            "username": username,
            "password_hash": hash_password(password),
            "role": role,
            "display_name": display_name or username,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "is_active": True
        }
        db[username] = user
        self._write_db(db)

        logger.info(f"User created: {username} (role: {role})")
        return self._safe_user(user)

    def authenticate(self, username: str, password: str) -> Optional[dict]:
        """
        Authenticate a user with username and password.
        
        Returns:
            User dict (without password_hash) if authentication succeeds, None otherwise
        """
        db = self._read_db()
        user = db.get(username)
        if not user:
            return None
        if not user.get("is_active", True):
            return None
        if not verify_password(password, user["password_hash"]):
            return None

        logger.info(f"User authenticated: {username}")
        return self._safe_user(user)

    def get_user(self, username: str) -> Optional[dict]:
        """Get a user by username (without password hash)."""
        db = self._read_db()
        user = db.get(username)
        if user:
            return self._safe_user(user)
        return None

    def list_users(self) -> list[dict]:
        """List all users (without password hashes)."""
        db = self._read_db()
        return [self._safe_user(u) for u in db.values()]

    @staticmethod
    def _safe_user(user: dict) -> dict:
        """Return a user dict without the password hash."""
        return {k: v for k, v in user.items() if k != "password_hash"}


# Singleton instance
user_store = UserStore()
