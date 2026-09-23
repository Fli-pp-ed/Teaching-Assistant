import json
import time
from pathlib import Path

from fastapi.testclient import TestClient
from pptx import Presentation
from pptx.chart.data import ChartData
from pptx.util import Inches

from app.api import create_app
from app.llm import GenerationRequestError
from app.llm import GenerationResult, StreamEvent


class TestGenerator:
    provider = "remote"
    model = "test-api-model"

    def __call__(self, question, results):
        return f"API 根据课程资料生成的回答：{results[0].chunk.text} [资料1]"

    def generate(self, question, results):
        return GenerationResult(
            text=self(question, results),
            provider=self.provider,
            model=self.model,
            latency_ms=42,
            prompt_tokens=80,
            completion_tokens=20,
            total_tokens=100,
            retry_count=0,
        )

    def stream(self, question, results):
        yield StreamEvent(kind="delta", text="API 流式回答：")
        yield StreamEvent(kind="delta", text=f"{results[0].chunk.text} [资料1]")
        yield StreamEvent(
            kind="done",
            result=GenerationResult(
                text=f"API 流式回答：{results[0].chunk.text} [资料1]",
                provider=self.provider,
                model=self.model,
                latency_ms=55,
                prompt_tokens=90,
                completion_tokens=22,
                total_tokens=112,
                retry_count=0,
            ),
        )


class FailingGenerator:
    provider = "remote"
    model = "failing-model"

    def __call__(self, question, results):
        raise GenerationRequestError("模型 API 请求失败（HTTP 429）")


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
        activity_db=tmp_path / "activity.sqlite3",
        generator=TestGenerator(),
        allowed_origins=["http://localhost:3000"],
    )
    return TestClient(app)


def test_health_and_course_list(tmp_path: Path):
    client = make_client(tmp_path)

    health = client.get("/api/health")
    courses = client.get("/api/courses")

    assert health.json()["status"] == "ok"
    assert health.json()["generation"] == {
        "provider": "remote",
        "configured": True,
        "model": "test-api-model",
        "mode": "api",
    }
    assert courses.status_code == 200
    assert courses.json()[0]["id"] == "ai_intro"
    assert courses.json()[0]["document_count"] == 1


def test_admin_login_protects_mutating_endpoints_when_configured(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RAG_ADMIN_USERNAME", "teacher")
    monkeypatch.setenv("RAG_ADMIN_PASSWORD", "correct horse battery staple")
    client = make_client(tmp_path)

    denied = client.post(
        "/api/courses",
        json={"id": "secure_course", "name": "安全课程"},
    )
    login = client.post(
        "/api/admin/login",
        json={"username": "teacher", "password": "correct horse battery staple"},
    )
    created = client.post(
        "/api/courses",
        headers={"Authorization": f"Bearer {login.json()['access_token']}"},
        json={"id": "secure_course", "name": "安全课程"},
    )

    assert denied.status_code == 401
    assert login.status_code == 200
    assert created.status_code == 201


def test_course_permissions_restrict_student_and_write_actions(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RAG_ADMIN_USERNAME", "owner")
    monkeypatch.setenv("RAG_ADMIN_PASSWORD", "owner-secret")
    monkeypatch.setenv(
        "RAG_USERS_JSON",
        json.dumps([{"username": "student", "password": "student-secret", "role": "student"}]),
    )
    client = make_client(tmp_path)
    admin = client.post(
        "/api/admin/login",
        json={"username": "owner", "password": "owner-secret"},
    ).json()["access_token"]
    student = client.post(
        "/api/admin/login",
        json={"username": "student", "password": "student-secret"},
    ).json()["access_token"]
    grant = client.post(
        "/api/courses/ai_intro/permissions",
        headers={"Authorization": f"Bearer {admin}"},
        json={"username": "student", "role": "student"},
    )
    allowed = client.get(
        "/api/courses/ai_intro/documents",
        headers={"Authorization": f"Bearer {student}"},
    )
    denied = client.post(
        "/api/courses/ai_intro/reindex",
        headers={"Authorization": f"Bearer {student}"},
    )
    opened = client.get(
        "/api/courses/ai_intro/documents/lesson.txt",
        params={"access_token": student},
    )

    assert grant.status_code == 201
    assert allowed.status_code == 200
    assert denied.status_code == 403
    assert opened.status_code == 200


def test_audit_endpoint_records_course_mutations(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RAG_ADMIN_USERNAME", "owner")
    monkeypatch.setenv("RAG_ADMIN_PASSWORD", "owner-secret")
    client = make_client(tmp_path)
    token = client.post(
        "/api/admin/login",
        json={"username": "owner", "password": "owner-secret"},
    ).json()["access_token"]
    created = client.post(
        "/api/courses",
        headers={"Authorization": f"Bearer {token}"},
        json={"id": "audit_course", "name": "审计课程"},
    )
    logs = client.get(
        "/api/audit-logs",
        headers={"Authorization": f"Bearer {token}"},
    )

    assert created.status_code == 201
    assert logs.status_code == 200
    assert any(item["action"] == "course.create" for item in logs.json())


def test_document_review_status_can_be_updated(tmp_path: Path):
    client = make_client(tmp_path)
    client.post("/api/courses/ai_intro/reindex")

    updated = client.patch(
        "/api/courses/ai_intro/documents/lesson.txt/review",
        json={"status": "rejected"},
    )
    documents = client.get("/api/courses/ai_intro/documents").json()

    assert updated.status_code == 200
    assert updated.json()["review_status"] == "rejected"
    assert documents[0]["review_status"] == "rejected"


def test_background_reindex_reports_progress_and_completion(tmp_path: Path):
    client = make_client(tmp_path)

    submitted = client.post("/api/courses/ai_intro/reindex/async")
    assert submitted.status_code == 202
    task_id = submitted.json()["id"]

    task = submitted.json()
    for _ in range(100):
        task = client.get(f"/api/tasks/{task_id}").json()
        if task["status"] in {"completed", "failed"}:
            break
        time.sleep(0.01)

    assert task["status"] == "completed"
    assert task["progress"] == 100
    assert task["result"]["indexed"] is True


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
    assert body["answer"].startswith("API 根据课程资料生成的回答")
    assert body["sources"][0]["file_name"] == "lesson.txt"
    assert body["sources"][0]["page"] == 1
    assert body["conversation_id"]
    assert body["message_id"] > 0
    assert body["generation"] == {
        "provider": "remote",
        "model": "test-api-model",
        "latency_ms": 42,
        "prompt_tokens": 80,
        "completion_tokens": 20,
        "total_tokens": 100,
        "retry_count": 0,
    }


def test_unknown_course_returns_404(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.post(
        "/api/chat",
        json={"course_id": "missing", "question": "什么是机器学习？"},
    )

    assert response.status_code == 404


def test_chat_requires_configured_generation_api(tmp_path: Path, monkeypatch):
    for name in ("LLM_API_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    course_dir = tmp_path / "data" / "ai_intro"
    course_dir.mkdir(parents=True)
    (course_dir / "lesson.txt").write_text("监督学习使用带标签的数据。", encoding="utf-8")
    client = TestClient(
        create_app(
            data_root=tmp_path / "data",
            index_root=tmp_path / "index",
            activity_db=tmp_path / "activity.sqlite3",
            auto_configure=False,
        )
    )

    health = client.get("/api/health")
    response = client.post(
        "/api/chat",
        json={"course_id": "ai_intro", "question": "监督学习使用什么数据？"},
    )

    assert health.json()["generation"]["configured"] is False
    assert response.status_code == 503
    assert "配置大模型 API" in response.json()["detail"]


def test_model_api_failure_returns_502_without_marking_backend_unavailable(tmp_path: Path):
    course_dir = tmp_path / "data" / "ai_intro"
    course_dir.mkdir(parents=True)
    (course_dir / "lesson.txt").write_text("监督学习使用带标签的数据。", encoding="utf-8")
    client = TestClient(
        create_app(
            data_root=tmp_path / "data",
            index_root=tmp_path / "index",
            activity_db=tmp_path / "activity.sqlite3",
            generator=FailingGenerator(),
        )
    )

    response = client.post(
        "/api/chat",
        json={"course_id": "ai_intro", "question": "监督学习使用什么数据？"},
    )
    health = client.get("/api/health")

    assert response.status_code == 502
    assert "HTTP 429" in response.json()["detail"]
    assert health.status_code == 200
    assert health.json()["generation"]["configured"] is True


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


def test_upload_pptx_indexes_each_slide_and_preserves_slide_number(tmp_path: Path):
    client = make_client(tmp_path)
    presentation_path = tmp_path / "chapter.pptx"
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "离散系统稳定性"
    slide.placeholders[1].text = "系统稳定的充要条件是冲激响应绝对可和。"
    presentation.save(presentation_path)

    upload = client.post(
        "/api/courses/ai_intro/documents",
        files={
            "file": (
                "chapter.pptx",
                presentation_path.read_bytes(),
                "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            )
        },
    )
    answer = client.post(
        "/api/chat",
        json={"course_id": "ai_intro", "question": "离散系统稳定的条件是什么？"},
    )

    assert upload.status_code == 201
    assert upload.json()["document_count"] == 2
    assert answer.status_code == 200
    pptx_source = next(
        source
        for source in answer.json()["sources"]
        if source["file_name"] == "chapter.pptx"
    )
    assert pptx_source["page"] == 1


def test_visual_elements_endpoint_exposes_formula_and_chart_pages(tmp_path: Path):
    client = make_client(tmp_path)
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[5])
    slide.shapes.title.text = "公式与图表"
    slide.shapes.add_textbox(Inches(1), Inches(1.5), Inches(5), Inches(0.5)).text = "H(z) = Y(z) / X(z)"
    chart_data = ChartData()
    chart_data.categories = ["f1", "f2"]
    chart_data.add_series("幅度", (1, 2))
    slide.shapes.add_chart(51, Inches(1), Inches(2), Inches(5), Inches(3), chart_data)
    presentation_path = tmp_path / "visuals.pptx"
    presentation.save(presentation_path)

    upload = client.post(
        "/api/courses/ai_intro/documents",
        files={"file": ("visuals.pptx", presentation_path.read_bytes())},
    )
    visuals = client.get("/api/courses/ai_intro/documents/visuals.pptx/visuals")

    assert upload.status_code == 201
    assert visuals.status_code == 200
    assert visuals.json()[0]["formula_count"] == 1
    assert visuals.json()[0]["chart_count"] == 1
    assert visuals.json()[0]["visual_elements"] == ["formula", "chart"]
    assert visuals.json()[0]["formulas"][0]["latex"]
    assert visuals.json()[0]["charts"][0]["series"][0]["name"] == "幅度"


def test_progress_and_review_plan_endpoints_are_user_scoped(tmp_path: Path):
    client = make_client(tmp_path)

    recorded = client.post(
        "/api/courses/ai_intro/progress",
        json={"topic": "监督学习", "mastery": 0.4},
    )
    created = client.post(
        "/api/courses/ai_intro/review-plan",
        json={"goal": "考前复习", "topics": ["监督学习"], "days": 3, "daily_minutes": 30},
    )
    latest = client.get("/api/courses/ai_intro/review-plan")

    assert recorded.status_code == 200
    assert recorded.json()["interval_days"] == 1
    assert created.status_code == 200
    assert created.json()["items"][0]["topic"] == "监督学习"
    assert latest.json()["id"] == created.json()["id"]


def test_upload_legacy_ppt_returns_conversion_instruction(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.post(
        "/api/courses/ai_intro/documents",
        files={"file": ("chapter.ppt", b"legacy", "application/vnd.ms-powerpoint")},
    )

    assert response.status_code == 400
    assert "另存为 .pptx" in response.json()["detail"]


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


def test_create_and_filter_courses(tmp_path: Path):
    client = make_client(tmp_path)

    created = client.post(
        "/api/courses",
        json={
            "id": "data_structures",
            "name": "数据结构",
            "teacher": "李老师",
            "semester": "2026-2027-1",
            "description": "算法与数据结构课程资料",
        },
    )
    filtered = client.get(
        "/api/courses",
        params={"teacher": "李老师", "semester": "2026-2027-1"},
    )

    assert created.status_code == 201
    assert created.json()["id"] == "data_structures"
    assert created.json()["document_count"] == 0
    assert [course["id"] for course in filtered.json()] == ["data_structures"]


def test_course_documents_can_be_listed(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.get("/api/courses/ai_intro/documents")

    assert response.status_code == 200
    assert response.json()[0]["file_name"] == "lesson.txt"
    assert response.json()[0]["type"] == ".txt"
    assert response.json()[0]["size"] > 0
    assert response.json()[0]["status"] == "pending"
    assert response.json()[0]["indexed"] is False


def test_reindex_writes_per_document_parsing_metrics(tmp_path: Path):
    client = make_client(tmp_path)

    rebuilt = client.post("/api/courses/ai_intro/reindex")
    documents = client.get("/api/courses/ai_intro/documents").json()

    assert rebuilt.status_code == 200
    assert documents[0]["status"] == "indexed"
    assert documents[0]["indexed"] is True
    assert documents[0]["pages"] == 1
    assert documents[0]["chunks"] >= 1
    assert documents[0]["ocr_pages"] == 0
    assert documents[0]["pending_ocr_pages"] == 0
    assert documents[0]["indexed_at"]


def test_single_document_reindex_returns_updated_document_status(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.post(
        "/api/courses/ai_intro/documents/lesson.txt/reindex"
    )

    assert response.status_code == 200
    assert response.json()["file_name"] == "lesson.txt"
    assert response.json()["status"] == "indexed"


def test_document_can_be_deleted_and_course_index_is_rebuilt(tmp_path: Path):
    client = make_client(tmp_path)
    client.post(
        "/api/courses/ai_intro/documents",
        files={"file": ("exam.txt", "考试范围是第一章。".encode("utf-8"))},
    )

    deleted = client.delete("/api/courses/ai_intro/documents/exam.txt")
    remaining = client.get("/api/courses/ai_intro/documents").json()

    assert deleted.status_code == 200
    assert deleted.json()["document_count"] == 1
    assert [document["file_name"] for document in remaining] == ["lesson.txt"]
    assert remaining[0]["status"] == "indexed"


def test_deleting_last_document_removes_stale_index(tmp_path: Path):
    client = make_client(tmp_path)
    client.post("/api/courses/ai_intro/reindex")

    deleted = client.delete("/api/courses/ai_intro/documents/lesson.txt")

    assert deleted.status_code == 200
    assert deleted.json()["document_count"] == 0
    assert deleted.json()["indexed"] is False
    assert client.get("/api/courses/ai_intro/documents").json() == []


def test_course_document_can_be_opened_from_a_source_citation(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.get("/api/courses/ai_intro/documents/lesson.txt")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "监督学习" in response.text
    assert "inline" in response.headers["content-disposition"]


def test_course_document_path_traversal_is_rejected(tmp_path: Path):
    client = make_client(tmp_path)

    response = client.get(
        "/api/courses/ai_intro/documents/%2E%2E%2Fcourse.json"
    )

    assert response.status_code in {400, 404}


def test_conversation_history_and_feedback_are_persisted(tmp_path: Path):
    client = make_client(tmp_path)
    chat = client.post(
        "/api/chat",
        json={"course_id": "ai_intro", "question": "强化学习依据什么学习？"},
    ).json()

    conversations = client.get(
        "/api/conversations", params={"course_id": "ai_intro"}
    )
    detail = client.get(f"/api/conversations/{chat['conversation_id']}")
    feedback = client.post(
        "/api/feedback",
        json={"message_id": chat["message_id"], "rating": "helpful"},
    )
    changed = client.post(
        "/api/feedback",
        json={"message_id": chat["message_id"], "rating": "unhelpful"},
    )

    assert conversations.status_code == 200
    assert conversations.json()[0]["message_count"] == 2
    assert [message["role"] for message in detail.json()["messages"]] == [
        "user",
        "assistant",
    ]
    assert feedback.status_code == 200
    assert changed.json()["rating"] == "unhelpful"
    assert client.get(f"/api/conversations/{chat['conversation_id']}").json()[
        "messages"
    ][1]["feedback"] == "unhelpful"
    assert detail.json()["messages"][1]["generation"]["total_tokens"] == 100


def test_usage_metrics_aggregate_api_calls(tmp_path: Path):
    client = make_client(tmp_path)
    client.post(
        "/api/chat",
        json={"course_id": "ai_intro", "question": "监督学习使用什么数据？"},
    )
    client.post(
        "/api/chat",
        json={"course_id": "ai_intro", "question": "强化学习依据什么学习？"},
    )

    response = client.get("/api/metrics/usage")

    assert response.status_code == 200
    assert response.json() == {
        "requests": 2,
        "total_tokens": 200,
        "average_latency_ms": 42.0,
        "retries": 0,
    }


def test_rate_limit_stops_excess_model_api_calls(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RAG_RATE_LIMIT_PER_MINUTE", "1")
    monkeypatch.setenv("RAG_DAILY_TOKEN_BUDGET", "0")
    client = make_client(tmp_path)

    first = client.post(
        "/api/chat",
        json={"course_id": "ai_intro", "question": "监督学习是什么？"},
    )
    second = client.post(
        "/api/chat",
        json={"course_id": "ai_intro", "question": "强化学习是什么？"},
    )

    assert first.status_code == 200
    assert second.status_code == 429
    assert "每分钟" in second.json()["detail"]


def test_daily_token_budget_stops_new_model_api_calls(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RAG_RATE_LIMIT_PER_MINUTE", "0")
    monkeypatch.setenv("RAG_DAILY_TOKEN_BUDGET", "100")
    client = make_client(tmp_path)

    first = client.post(
        "/api/chat",
        json={"course_id": "ai_intro", "question": "监督学习是什么？"},
    )
    second = client.post(
        "/api/chat",
        json={"course_id": "ai_intro", "question": "强化学习是什么？"},
    )

    assert first.status_code == 200
    assert second.status_code == 429
    assert "每日 token 预算" in second.json()["detail"]


def test_stream_chat_emits_sources_deltas_and_persisted_done_event(tmp_path: Path):
    client = make_client(tmp_path)

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"course_id": "ai_intro", "question": "监督学习使用什么数据？"},
    ) as response:
        body = "".join(response.iter_text())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: sources" in body
    assert '"file_name": "lesson.txt"' in body
    assert body.count("event: delta") == 2
    assert "event: done" in body
    done_data = next(
        json.loads(line.removeprefix("data: "))
        for block in body.split("\n\n")
        if block.startswith("event: done")
        for line in block.splitlines()
        if line.startswith("data: ")
    )
    assert done_data["message_id"] > 0
    assert done_data["generation"]["total_tokens"] == 112
    history = client.get(
        f"/api/conversations/{done_data['conversation_id']}"
    ).json()
    assert history["messages"][1]["content"].startswith("API 流式回答")
