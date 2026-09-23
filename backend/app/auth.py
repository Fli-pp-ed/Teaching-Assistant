import base64
import hashlib
import hmac
import json
import os
import time
from typing import Optional


class AdminAuth:
    def __init__(self):
        self.username = os.getenv("RAG_ADMIN_USERNAME", "admin").strip() or "admin"
        self.password = os.getenv("RAG_ADMIN_PASSWORD", "")
        configured_secret = os.getenv("RAG_ADMIN_TOKEN_SECRET", "")
        self.secret = (
            configured_secret.encode("utf-8")
            if configured_secret
            else hashlib.sha256(
                f"course-rag:{self.username}:{self.password}".encode("utf-8")
            ).digest()
        )
        self.ttl_seconds = max(300, int(os.getenv("RAG_ADMIN_TOKEN_TTL", "28800")))

    @property
    def configured(self) -> bool:
        return bool(self.password)

    def login(self, username: str, password: str) -> str:
        if not self.configured or not (
            hmac.compare_digest(username, self.username)
            and hmac.compare_digest(password, self.password)
        ):
            raise PermissionError("管理员用户名或密码错误")
        payload = {
            "sub": self.username,
            "role": "admin",
            "exp": int(time.time()) + self.ttl_seconds,
        }
        encoded = _encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        signature = _encode(hmac.new(self.secret, encoded.encode("ascii"), hashlib.sha256).digest())
        return f"{encoded}.{signature}"

    def require(self, authorization: Optional[str]) -> str:
        if not self.configured:
            return self.username
        if not authorization or not authorization.startswith("Bearer "):
            raise PermissionError("需要管理员登录")
        token = authorization.removeprefix("Bearer ").strip()
        try:
            encoded, supplied = token.split(".", 1)
            expected = _encode(
                hmac.new(self.secret, encoded.encode("ascii"), hashlib.sha256).digest()
            )
            if not hmac.compare_digest(supplied, expected):
                raise ValueError
            payload = json.loads(_decode(encoded))
            if payload.get("sub") != self.username or payload.get("role") != "admin":
                raise ValueError
            if int(payload.get("exp", 0)) < int(time.time()):
                raise ValueError
            return self.username
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise PermissionError("管理员登录已失效") from exc


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
