import json
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import Answer


class UsageLimitExceededError(RuntimeError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ActivityStore:
    """SQLite persistence for conversations, messages, and answer feedback."""

    def __init__(self, database_path: Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    course_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    grounded INTEGER,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    generation_json TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(id)
                );
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id INTEGER NOT NULL UNIQUE,
                    rating TEXT NOT NULL CHECK(rating IN ('helpful', 'unhelpful')),
                    comment TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(message_id) REFERENCES messages(id)
                );
                CREATE INDEX IF NOT EXISTS idx_conversations_course_updated
                ON conversations(course_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, id);
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(messages)")
            }
            if "generation_json" not in columns:
                connection.execute(
                    "ALTER TABLE messages ADD COLUMN generation_json TEXT"
                )
            connection.execute("PRAGMA optimize")

    def record_exchange(
        self,
        course_id: str,
        question: str,
        answer: Answer,
        conversation_id: Optional[str] = None,
    ) -> tuple[str, int]:
        timestamp = _now()
        identifier = conversation_id or uuid.uuid4().hex
        sources = [
            {
                "file_name": result.chunk.source,
                "page": result.chunk.page,
                "excerpt": result.chunk.text[:500],
                "score": round(result.score, 4),
                "formula_count": int(result.chunk.metadata.get("formula_count", "0")),
                "chart_count": int(result.chunk.metadata.get("chart_count", "0")),
                "visual_elements": [
                    item
                    for item in result.chunk.metadata.get("visual_elements", "").split(",")
                    if item
                ],
            }
            for result in answer.sources
        ]
        with self._connect() as connection:
            existing = connection.execute(
                "SELECT course_id FROM conversations WHERE id = ?", (identifier,)
            ).fetchone()
            if existing and existing["course_id"] != course_id:
                raise ValueError("该会话不属于当前课程")
            if not existing:
                connection.execute(
                    "INSERT INTO conversations(id, course_id, title, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (identifier, course_id, question[:60], timestamp, timestamp),
                )
            connection.execute(
                "INSERT INTO messages(conversation_id, role, content, grounded, sources_json, generation_json, created_at) "
                "VALUES (?, 'user', ?, NULL, '[]', NULL, ?)",
                (identifier, question, timestamp),
            )
            cursor = connection.execute(
                "INSERT INTO messages(conversation_id, role, content, grounded, sources_json, generation_json, created_at) "
                "VALUES (?, 'assistant', ?, ?, ?, ?, ?)",
                (
                    identifier,
                    answer.text,
                    int(answer.grounded),
                    json.dumps(sources, ensure_ascii=False),
                    json.dumps(answer.generation, ensure_ascii=False)
                    if answer.generation
                    else None,
                    timestamp,
                ),
            )
            connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (timestamp, identifier),
            )
            return identifier, int(cursor.lastrowid)

    def list_conversations(self, course_id: Optional[str] = None) -> List[Dict[str, Any]]:
        query = (
            "SELECT c.id, c.course_id, c.title, c.created_at, c.updated_at, "
            "COUNT(m.id) AS message_count FROM conversations c "
            "LEFT JOIN messages m ON m.conversation_id = c.id"
        )
        parameters: tuple[Any, ...] = ()
        if course_id:
            query += " WHERE c.course_id = ?"
            parameters = (course_id,)
        query += " GROUP BY c.id ORDER BY c.updated_at DESC"
        with self._connect() as connection:
            return [dict(row) for row in connection.execute(query, parameters)]

    def get_conversation(self, conversation_id: str) -> Dict[str, Any]:
        with self._connect() as connection:
            conversation = connection.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            if not conversation:
                raise KeyError(conversation_id)
            messages = connection.execute(
                "SELECT m.*, f.rating AS feedback FROM messages m "
                "LEFT JOIN feedback f ON f.message_id = m.id "
                "WHERE m.conversation_id = ? ORDER BY m.id",
                (conversation_id,),
            ).fetchall()
        return {
            **dict(conversation),
            "messages": [self._message_dict(row) for row in messages],
        }

    def save_feedback(self, message_id: int, rating: str, comment: str = "") -> Dict[str, Any]:
        if rating not in {"helpful", "unhelpful"}:
            raise ValueError("反馈只能是 helpful 或 unhelpful")
        timestamp = _now()
        with self._connect() as connection:
            message = connection.execute(
                "SELECT role FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
            if not message or message["role"] != "assistant":
                raise KeyError(message_id)
            connection.execute(
                "INSERT INTO feedback(message_id, rating, comment, created_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(message_id) DO UPDATE SET "
                "rating = excluded.rating, comment = excluded.comment, created_at = excluded.created_at",
                (message_id, rating, comment[:500], timestamp),
            )
        return {"message_id": message_id, "rating": rating, "comment": comment[:500]}

    def usage_metrics(self) -> Dict[str, Any]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT generation_json FROM messages "
                "WHERE role = 'assistant' AND generation_json IS NOT NULL"
            ).fetchall()
        generations = [json.loads(row["generation_json"]) for row in rows]
        requests = len(generations)
        latencies = [
            int(item["latency_ms"])
            for item in generations
            if item.get("latency_ms") is not None
        ]
        return {
            "requests": requests,
            "total_tokens": sum(int(item.get("total_tokens") or 0) for item in generations),
            "average_latency_ms": round(sum(latencies) / len(latencies), 2)
            if latencies
            else 0.0,
            "retries": sum(int(item.get("retry_count") or 0) for item in generations),
        }

    def assert_generation_allowed(
        self, rate_limit_per_minute: int = 0, daily_token_budget: int = 0
    ) -> None:
        """Reject a new paid generation call when a configured limit is exhausted."""
        now = datetime.now(timezone.utc)
        with self._connect() as connection:
            if rate_limit_per_minute > 0:
                cutoff = (now - timedelta(minutes=1)).isoformat(timespec="seconds")
                recent_requests = connection.execute(
                    "SELECT COUNT(*) FROM messages WHERE role = 'assistant' "
                    "AND generation_json IS NOT NULL AND created_at >= ?",
                    (cutoff,),
                ).fetchone()[0]
                if recent_requests >= rate_limit_per_minute:
                    raise UsageLimitExceededError(
                        f"模型 API 每分钟请求上限为 {rate_limit_per_minute}，请稍后再试"
                    )

            if daily_token_budget > 0:
                day_start = f"{now.date().isoformat()}T00:00:00+00:00"
                rows = connection.execute(
                    "SELECT generation_json FROM messages WHERE role = 'assistant' "
                    "AND generation_json IS NOT NULL AND created_at >= ?",
                    (day_start,),
                ).fetchall()
                used_tokens = sum(
                    int(json.loads(row["generation_json"]).get("total_tokens") or 0)
                    for row in rows
                )
                if used_tokens >= daily_token_budget:
                    raise UsageLimitExceededError(
                        f"每日 token 预算 {daily_token_budget} 已用完，已暂停新的模型 API 调用"
                    )

    @staticmethod
    def _message_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "role": row["role"],
            "content": row["content"],
            "grounded": None if row["grounded"] is None else bool(row["grounded"]),
            "sources": json.loads(row["sources_json"]),
            "generation": json.loads(row["generation_json"])
            if row["generation_json"]
            else None,
            "feedback": row["feedback"],
            "created_at": row["created_at"],
        }
