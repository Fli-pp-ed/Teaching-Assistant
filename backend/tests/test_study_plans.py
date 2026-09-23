from datetime import datetime, timezone
from pathlib import Path

from app.study_plans import StudyPlanService


NOW = datetime(2026, 9, 20, 8, 0, tzinfo=timezone.utc)


def test_progress_updates_spaced_repetition_interval(tmp_path: Path):
    service = StudyPlanService(tmp_path / "activity.sqlite3")

    weak = service.record_progress("alice", "signals", "卷积", 0.35, now=NOW)
    strong = service.record_progress("alice", "signals", "采样定理", 0.9, now=NOW)

    assert weak["interval_days"] == 1
    assert strong["interval_days"] == 7
    assert weak["next_review_at"].startswith("2026-09-21")
    assert strong["next_review_at"].startswith("2026-09-27")


def test_review_plan_prioritizes_weak_topics_and_persists(tmp_path: Path):
    service = StudyPlanService(tmp_path / "activity.sqlite3")
    service.record_progress("alice", "signals", "卷积", 0.3, now=NOW)
    service.record_progress("alice", "signals", "采样定理", 0.9, now=NOW)

    plan = service.create_plan(
        "alice",
        "signals",
        goal="两周内完成期末复习",
        topics=["卷积", "采样定理", "傅里叶变换"],
        days=7,
        daily_minutes=45,
        now=NOW,
    )

    assert plan["goal"] == "两周内完成期末复习"
    assert plan["items"][0]["topic"] == "卷积"
    assert sum(item["minutes"] for item in plan["items"] if item["day"] == 1) <= 45
    assert service.get_latest_plan("alice", "signals")["id"] == plan["id"]


def test_empty_topic_list_uses_existing_progress_topics(tmp_path: Path):
    service = StudyPlanService(tmp_path / "activity.sqlite3")
    service.record_progress("alice", "signals", "Z 变换", 0.5, now=NOW)

    plan = service.create_plan(
        "alice", "signals", goal="巩固基础", topics=[], days=3, daily_minutes=30, now=NOW
    )

    assert {item["topic"] for item in plan["items"]} == {"Z 变换"}
