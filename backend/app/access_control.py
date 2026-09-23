"""Multi-user authentication, course permissions and immutable audit events."""

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


ROLES = {"admin", "teacher", "reviewer", "student"}
READ_ROLES = ROLES
WRITE_ROLES = {"admin", "teacher"}
REVIEW_ROLES = {"admin", "teacher", "reviewer"}


@dataclass(frozen=True)
class Principal:
    username: str
    role: str


class AccessControl:
    """SQLite-backed user directory and course-level authorization service.

    With no configured users it returns a legacy local admin principal so the
    offline development workflow remains backwards compatible.
    """

    def __init__(self, database_path: Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.username = os.getenv("RAG_ADMIN_USERNAME", "admin").strip() or "admin"
        self.secret = (
            os.getenv("RAG_ADMIN_TOKEN_SECRET", "")
            or f"course-rag:{self.username}:{os.getenv('RAG_ADMIN_PASSWORD', '')}"
        ).encode("utf-8")
        self.ttl_seconds = max(300, int(os.getenv("RAG_ADMIN_TOKEN_TTL", "28800")))
        self._initialize()
        self._seed_configured_users()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('admin','teacher','reviewer','student')),
                    enabled INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS course_permissions (
                    course_id TEXT NOT NULL,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('admin','teacher','reviewer','student')),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY(course_id, username),
                    FOREIGN KEY(username) REFERENCES users(username) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    actor TEXT NOT NULL,
                    actor_role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    course_id TEXT,
                    resource TEXT,
                    details_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_logs(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_audit_course ON audit_logs(course_id, created_at DESC);
                """
            )

    def _seed_configured_users(self) -> None:
        configured: list[dict[str, str]] = []
        password = os.getenv("RAG_ADMIN_PASSWORD", "")
        if password:
            configured.append(
                {"username": self.username, "password": password, "role": "admin"}
            )
        raw_users = os.getenv("RAG_USERS_JSON", "")
        if raw_users:
            try:
                parsed = json.loads(raw_users)
            except json.JSONDecodeError as exc:
                raise ValueError("RAG_USERS_JSON 必须是合法 JSON 数组") from exc
            if not isinstance(parsed, list):
                raise ValueError("RAG_USERS_JSON 必须是 JSON 数组")
            configured.extend(item for item in parsed if isinstance(item, dict))
        for item in configured:
            username = str(item.get("username", "")).strip()
            role = str(item.get("role", "student")).strip().lower()
            item_password = str(item.get("password", ""))
            if not username or not item_password or role not in ROLES:
                raise ValueError("用户配置必须包含 username、password 和有效 role")
            self.create_user(username, item_password, role)

    @property
    def configured(self) -> bool:
        with self._connect() as connection:
            return connection.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None

    def create_user(self, username: str, password: str, role: str = "student") -> dict:
        username = username.strip()
        role = role.strip().lower()
        if not username or not password or role not in ROLES:
            raise ValueError("用户名、密码或角色无效")
        timestamp = _now()
        password_hash = _hash_password(password)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO users(username,password_hash,role,created_at,updated_at) "
                "VALUES(?,?,?,?,?) ON CONFLICT(username) DO UPDATE SET "
                "password_hash=excluded.password_hash, role=excluded.role, enabled=1, updated_at=excluded.updated_at",
                (username, password_hash, role, timestamp, timestamp),
            )
        return {"username": username, "role": role, "enabled": True}

    def login(self, username: str, password: str) -> str:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT username,password_hash,role,enabled FROM users WHERE username = ?",
                (username.strip(),),
            ).fetchone()
        if not row or not row["enabled"] or not _verify_password(password, row["password_hash"]):
            raise PermissionError("用户名或密码错误")
        payload = {
            "sub": row["username"],
            "role": row["role"],
            "exp": int(time.time()) + self.ttl_seconds,
        }
        encoded = _encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        signature = _encode(hmac.new(self.secret, encoded.encode("ascii"), hashlib.sha256).digest())
        return f"{encoded}.{signature}"

    def require(self, authorization: Optional[str]) -> Principal:
        if not self.configured:
            return Principal(self.username, "admin")
        if not authorization or not authorization.startswith("Bearer "):
            raise PermissionError("需要登录")
        try:
            encoded, supplied = authorization.removeprefix("Bearer ").strip().split(".", 1)
            expected = _encode(hmac.new(self.secret, encoded.encode("ascii"), hashlib.sha256).digest())
            if not hmac.compare_digest(supplied, expected):
                raise ValueError
            payload = json.loads(_decode(encoded))
            if int(payload.get("exp", 0)) < int(time.time()):
                raise ValueError
            username = str(payload["sub"])
            role = str(payload["role"])
            with self._connect() as connection:
                row = connection.execute(
                    "SELECT role,enabled FROM users WHERE username = ?", (username,)
                ).fetchone()
            if not row or not row["enabled"] or role not in ROLES or row["role"] != role:
                raise ValueError
            return Principal(username, role)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            raise PermissionError("登录令牌已失效") from exc

    def can(self, principal: Principal, course_id: str, action: str) -> bool:
        if principal.role == "admin":
            return True
        with self._connect() as connection:
            row = connection.execute(
                "SELECT role FROM course_permissions WHERE course_id=? AND username=?",
                (course_id, principal.username),
            ).fetchone()
        role = str(row["role"]) if row else principal.role if course_id == "*" else ""
        allowed = {
            "read": READ_ROLES,
            "write": WRITE_ROLES,
            "review": REVIEW_ROLES,
            "manage": {"admin"},
        }.get(action, set())
        return role in allowed

    def grant_permission(self, course_id: str, username: str, role: str, actor: str) -> dict:
        role = role.strip().lower()
        if role not in ROLES:
            raise ValueError("无效的课程角色")
        timestamp = _now()
        with self._connect() as connection:
            if not connection.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
                raise KeyError(username)
            connection.execute(
                "INSERT INTO course_permissions(course_id,username,role,created_at,updated_at) VALUES(?,?,?,?,?) "
                "ON CONFLICT(course_id,username) DO UPDATE SET role=excluded.role,updated_at=excluded.updated_at",
                (course_id, username, role, timestamp, timestamp),
            )
        return {"course_id": course_id, "username": username, "role": role}

    def revoke_permission(self, course_id: str, username: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM course_permissions WHERE course_id=? AND username=?",
                (course_id, username),
            )

    def list_permissions(self, course_id: Optional[str] = None) -> list[dict]:
        query = "SELECT course_id,username,role,created_at,updated_at FROM course_permissions"
        params: tuple[Any, ...] = ()
        if course_id:
            query += " WHERE course_id=?"
            params = (course_id,)
        query += " ORDER BY course_id,username"
        with self._connect() as connection:
            return [dict(row) for row in connection.execute(query, params)]

    def list_users(self) -> list[dict]:
        with self._connect() as connection:
            return [
                {**dict(row), "enabled": bool(row["enabled"])}
                for row in connection.execute(
                    "SELECT username,role,enabled,created_at,updated_at FROM users ORDER BY username"
                )
            ]

    def audit(
        self,
        principal: Principal,
        action: str,
        course_id: Optional[str] = None,
        resource: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO audit_logs(actor,actor_role,action,course_id,resource,details_json,created_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (
                    principal.username,
                    principal.role,
                    action,
                    course_id,
                    resource,
                    json.dumps(details or {}, ensure_ascii=False),
                    _now(),
                ),
            )

    def list_audit_logs(
        self,
        course_id: Optional[str] = None,
        action: Optional[str] = None,
        limit: int = 200,
    ) -> list[dict]:
        clauses = []
        params: list[Any] = []
        if course_id:
            clauses.append("course_id=?")
            params.append(course_id)
        if action:
            clauses.append("action=?")
            params.append(action)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(limit, 1000)))
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT id,actor,actor_role,action,course_id,resource,details_json,created_at "
                f"FROM audit_logs{where} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        return [
            {**dict(row), "details": json.loads(row["details_json"])}
            for row in rows
        ]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 240_000)
    return f"pbkdf2_sha256$240000${_encode(salt)}${_encode(digest)}"


def _verify_password(password: str, encoded: str) -> bool:
    try:
        algorithm, rounds, salt, digest = encoded.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        candidate = hashlib.pbkdf2_hmac(
            "sha256", password.encode(), _decode(salt), int(rounds)
        )
        return hmac.compare_digest(_encode(candidate), digest)
    except (ValueError, TypeError):
        return False


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
