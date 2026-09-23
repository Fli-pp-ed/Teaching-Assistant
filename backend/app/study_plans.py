"""Persistent spaced-repetition progress and review-plan generation."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Optional


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class StudyPlanService:
    def __init__(self, database_path: Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS study_progress (
                    username TEXT NOT NULL,
                    course_id TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    mastery REAL NOT NULL,
                    interval_days INTEGER NOT NULL DEFAULT 1,
                    repetitions INTEGER NOT NULL DEFAULT 0,
                    last_reviewed TEXT NOT NULL,
                    next_review_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (username, course_id, topic)
                );
                CREATE TABLE IF NOT EXISTS review_plans (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL,
                    course_id TEXT NOT NULL,
                    goal TEXT NOT NULL,
                    days INTEGER NOT NULL,
                    daily_minutes INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS review_plan_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plan_id TEXT NOT NULL,
                    day INTEGER NOT NULL,
                    review_date TEXT NOT NULL,
                    topic TEXT NOT NULL,
                    activity TEXT NOT NULL,
                    minutes INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                );
                CREATE INDEX IF NOT EXISTS idx_progress_user_course
                    ON study_progress(username, course_id);
                CREATE INDEX IF NOT EXISTS idx_plan_user_course
                    ON review_plans(username, course_id, created_at);
                """
            )

    def record_progress(
        self,
        username: str,
        course_id: str,
        topic: str,
        mastery: float,
        *,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        topic = " ".join(topic.strip().split())
        if not topic:
            raise ValueError("复习主题不能为空")
        score = max(0.0, min(float(mastery), 1.0))
        current_time = now or _utc_now()
        previous = self._progress_row(username, course_id, topic)
        previous_interval = int(previous["interval_days"]) if previous else 1
        if score < 0.6:
            interval = 1
        elif score < 0.8:
            interval = min(max(previous_interval, 2) * 2, 14)
        else:
            interval = min(max(previous_interval, 3) * 2, 30)
            if previous is None:
                interval = 7
        next_review = current_time + timedelta(days=interval)
        repetitions = (int(previous["repetitions"]) if previous else 0) + 1
        stamp = current_time.isoformat()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO study_progress
                    (username, course_id, topic, mastery, interval_days,
                     repetitions, last_reviewed, next_review_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(username, course_id, topic) DO UPDATE SET
                    mastery=excluded.mastery,
                    interval_days=excluded.interval_days,
                    repetitions=excluded.repetitions,
                    last_reviewed=excluded.last_reviewed,
                    next_review_at=excluded.next_review_at,
                    updated_at=excluded.updated_at
                """,
                (username, course_id, topic, score, interval, repetitions, stamp, next_review.isoformat(), stamp),
            )
        return self._progress_dict(self._progress_row(username, course_id, topic))

    def list_progress(self, username: str, course_id: str) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM study_progress WHERE username = ? AND course_id = ? ORDER BY mastery ASC, topic ASC",
                (username, course_id),
            ).fetchall()
        return [self._progress_dict(row) for row in rows]

    def create_plan(
        self,
        username: str,
        course_id: str,
        *,
        goal: str,
        topics: Iterable[str],
        days: int = 7,
        daily_minutes: int = 30,
        now: Optional[datetime] = None,
    ) -> dict[str, Any]:
        days = max(1, min(int(days), 60))
        daily_minutes = max(10, min(int(daily_minutes), 240))
        current_time = now or _utc_now()
        normalized = list(dict.fromkeys(" ".join(str(topic).strip().split()) for topic in topics if str(topic).strip()))
        progress = {row["topic"]: row for row in self.list_progress(username, course_id)}
        if not normalized:
            normalized = list(progress)
        if not normalized:
            raise ValueError("至少提供一个复习主题，或先记录学习进度")
        # Unknown topics are treated as medium-priority; explicitly weak topics
        # should appear before new material so the plan repairs gaps first.
        normalized.sort(key=lambda topic: (float(progress.get(topic, {}).get("mastery", 0.5)), topic))
        plan_id = uuid.uuid4().hex
        stamp = current_time.isoformat()
        items = self._build_items(normalized, progress, days, daily_minutes, current_time)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO review_plans (id, username, course_id, goal, days, daily_minutes, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (plan_id, username, course_id, goal.strip() or "完成课程复习", days, daily_minutes, stamp),
            )
            connection.executemany(
                "INSERT INTO review_plan_items (plan_id, day, review_date, topic, activity, minutes, status) VALUES (?, ?, ?, ?, ?, ?, 'pending')",
                [(plan_id, item["day"], item["review_date"], item["topic"], item["activity"], item["minutes"]) for item in items],
            )
        return self._plan_dict(plan_id)

    def get_latest_plan(self, username: str, course_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT id FROM review_plans WHERE username = ? AND course_id = ? ORDER BY created_at DESC LIMIT 1",
                (username, course_id),
            ).fetchone()
        return self._plan_dict(row["id"]) if row else None

    def _build_items(self, topics, progress, days, daily_minutes, now):
        items = []
        for day in range(1, days + 1):
            topic = topics[(day - 1) % len(topics)]
            mastery = float(progress.get(topic, {}).get("mastery", 0.0))
            extra_topic = topics[day % len(topics)] if len(topics) > 1 and daily_minutes >= 40 else None
            slots = [(topic, max(10, min(daily_minutes, 30 if extra_topic else daily_minutes)))]
            if extra_topic and extra_topic != topic:
                slots = [(topic, daily_minutes // 2), (extra_topic, daily_minutes - daily_minutes // 2)]
            for selected, minutes in slots:
                activity = "重点回顾与自测" if mastery < 0.6 else ("间隔复习" if mastery < 0.8 else "快速回忆与练习")
                items.append({"day": day, "review_date": (now + timedelta(days=day - 1)).date().isoformat(), "topic": selected, "activity": activity, "minutes": minutes})
        return items

    def _progress_row(self, username, course_id, topic):
        with self._connect() as connection:
            return connection.execute(
                "SELECT * FROM study_progress WHERE username = ? AND course_id = ? AND topic = ?",
                (username, course_id, topic),
            ).fetchone()

    def _plan_dict(self, plan_id):
        with self._connect() as connection:
            plan = connection.execute("SELECT * FROM review_plans WHERE id = ?", (plan_id,)).fetchone()
            items = connection.execute("SELECT day, review_date, topic, activity, minutes, status FROM review_plan_items WHERE plan_id = ? ORDER BY day, id", (plan_id,)).fetchall()
        if not plan:
            return None
        result = dict(plan)
        result["items"] = [dict(item) for item in items]
        return result

    @staticmethod
    def _progress_dict(row):
        result = dict(row)
        result["mastery"] = round(float(result["mastery"]), 3)
        return result
