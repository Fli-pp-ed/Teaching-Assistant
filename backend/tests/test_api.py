import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.api import create_app


def make_client(tmp_path: Path) -> TestClient:
    course_dir = tmp_path / "data" / "ai_intro"
    course_dir.mkdir(parents=True)
    (course_dir / "course.json").write_text(
        json.dumps(
            {
                "id": "ai_intro",
                "name": "人工智能导论",
                "teacher": "张老师",
                "semester": "2025-2026-1",
                "description": "课程知识库测试",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (course_dir / "lesson.txt").write_text(
        "监督学习使用带标签的数据。强化学习依据奖励信号学习策略。",
        encoding="utf-8",
    )
    app = create_app(
        data_root=tmp_path / "data",
        index_root=tmp_path / "index",
        allowed_origins=["http://localhost:3000"],
    )
    return TestClient(app)


def test_health_and_course_list(tmp_path: Path):
    client = make_client(tmp_path)

    health = client.get("/api/health")
    courses = client.get("/api/courses")

    assert health.json()["status"] == "ok"
    assert courses.status_code == 200
    assert courses.json()[0]["id"] == "ai_intro"
    assert courses.json()[0]["document_count"] == 1


def test_chat_returns_answer_and_sources(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.post(
        "/api/chat",
        json={
            "course_id": "ai_intro",
            "question": "监督学习使用什么数据？",
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is True
    assert body["sources"][0]["file_name"] == "lesson.txt"
    assert body["sources"][0]["page"] == 1


def test_unknown_course_returns_404(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.post(
        "/api/chat",
        json={"course_id": "missing", "question": "什么是机器学习？"},
    )

    assert response.status_code == 404


def test_upload_rejects_unsupported_file(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.post(
        "/api/courses/ai_intro/documents",
        files={"file": ("malware.exe", b"not a document")},
    )

    assert response.status_code == 400


def test_upload_document_rebuilds_course_index(tmp_path: Path):
    client = make_client(tmp_path)

    upload = client.post(
        "/api/courses/ai_intro/documents",
        files={
            "file": (
                "exam.txt",
                "考试题型包括选择题和简答题。".encode("utf-8"),
                "text/plain",
            )
        },
    )
    answer = client.post(
        "/api/chat",
        json={"course_id": "ai_intro", "question": "考试题型包括什么？"},
    )

    assert upload.status_code == 201
    assert upload.json()["document_count"] == 2
    assert answer.json()["grounded"] is True
    assert answer.json()["sources"][0]["file_name"] == "exam.txt"


def test_cors_allows_local_frontend(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.options(
        "/api/chat",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:3000"
