import os
import json
import mimetypes
from pathlib import Path
from typing import Any, List, Literal, Optional

from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from .activity_store import ActivityStore, UsageLimitExceededError
from .access_control import AccessControl, Principal
from .models import Answer
from .task_queue import TaskQueue
from .ocr import OCRExtractor, get_ocr_status
from .course_service import (
    CourseNotFoundError,
    CourseService,
    UnsupportedDocumentError,
)
from .llm import (
    GenerationNotConfiguredError,
    GenerationRequestError,
    Generator,
    get_generation_status,
)
from .study_agent import CourseStudyAgent
from .study_plans import StudyPlanService


class CourseResponse(BaseModel):
    id: str
    name: str
    teacher: str
    semester: str
    description: str
    document_count: int
    indexed: bool


class ChatRequest(BaseModel):
    course_id: str
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=8)
    conversation_id: Optional[str] = None


class SourceResponse(BaseModel):
    file_name: str
    page: int
    excerpt: str
    score: float
    formula_count: int = 0
    chart_count: int = 0
    visual_elements: List[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    answer: str
    grounded: bool
    sources: List[SourceResponse]
    conversation_id: str
    message_id: int
    generation: Optional[dict] = None


class CourseCreateRequest(BaseModel):
    id: str = Field(min_length=2, max_length=64)
    name: str = Field(min_length=1, max_length=100)
    teacher: str = Field(default="未设置", max_length=100)
    semester: str = Field(default="未设置", max_length=50)
    description: str = Field(default="课程资料智能问答", max_length=500)


class DocumentResponse(BaseModel):
    file_name: str
    type: str
    size: int
    modified_at: str
    pages: int
    chunks: int
    ocr_pages: int
    pending_ocr_pages: int
    status: Literal["pending", "outdated", "indexed"]
    indexed: bool
    indexed_at: Optional[str] = None
    review_status: Literal["pending", "approved", "rejected"]
    formula_count: int = 0
    chart_count: int = 0
    visual_elements: List[str] = Field(default_factory=list)


class DocumentVisualResponse(BaseModel):
    file_name: str
    page: int
    formula_count: int
    chart_count: int
    visual_elements: List[str]
    formulas: List[dict] = Field(default_factory=list)
    charts: List[dict] = Field(default_factory=list)
    excerpt: str


class AgentRequest(BaseModel):
    course_id: str
    message: str = Field(min_length=1, max_length=2000)


class AgentResponse(BaseModel):
    answer: str
    course_id: str
    tools_used: List[dict] = Field(default_factory=list)


class ProgressRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=200)
    mastery: float = Field(ge=0, le=1)


class ReviewPlanRequest(BaseModel):
    goal: str = Field(default="完成课程复习", max_length=500)
    topics: List[str] = Field(default_factory=list, max_length=30)
    days: int = Field(default=7, ge=1, le=60)
    daily_minutes: int = Field(default=30, ge=10, le=240)


class FeedbackRequest(BaseModel):
    message_id: int
    rating: Literal["helpful", "unhelpful"]
    comment: str = Field(default="", max_length=500)


class AdminLoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=1, max_length=500)


class DocumentReviewRequest(BaseModel):
    status: Literal["pending", "approved", "rejected"]


class CoursePermissionRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    role: Literal["admin", "teacher", "reviewer", "student"]


class UserCreateRequest(BaseModel):
    username: str = Field(min_length=1, max_length=100)
    password: str = Field(min_length=8, max_length=500)
    role: Literal["admin", "teacher", "reviewer", "student"] = "student"


class TaskResponse(BaseModel):
    id: str
    kind: str
    course_id: str
    file_name: Optional[str]
    status: Literal["queued", "running", "completed", "failed"]
    progress: int
    message: str
    result: Optional[dict]
    error: Optional[str]
    created_at: str
    updated_at: str


def create_app(
    data_root: Optional[Path] = None,
    index_root: Optional[Path] = None,
    activity_db: Optional[Path] = None,
    allowed_origins: Optional[List[str]] = None,
    generator: Optional[Generator] = None,
    ocr: Optional[OCRExtractor] = None,
    agent_model: Any = None,
    auto_configure: bool = True,
) -> FastAPI:
    backend_root = Path(__file__).resolve().parent.parent
    service = CourseService(
        data_root=data_root or backend_root / "data",
        index_root=index_root or backend_root / "index",
        generator=generator,
        ocr=ocr,
        auto_configure=auto_configure,
    )
    activity = ActivityStore(activity_db or backend_root / "runtime" / "activity.sqlite3")
    access = AccessControl(activity_db or backend_root / "runtime" / "activity.sqlite3")
    study_plans = StudyPlanService(activity_db or backend_root / "runtime" / "activity.sqlite3")
    study_agent = CourseStudyAgent(service, study_plans, model=agent_model)
    tasks = TaskQueue(max_workers=int(os.getenv("RAG_TASK_WORKERS", "2")))
    app = FastAPI(
        title="课程智答 API",
        description="基于 LlamaIndex 与 FAISS 的课程资料问答服务",
        version="0.3.0",
    )
    origins = allowed_origins or [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:3000,http://127.0.0.1:3000,"
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    def require_user(authorization: Optional[str]) -> Principal:
        try:
            return access.require(authorization)
        except PermissionError as exc:
            raise HTTPException(
                status_code=401,
                detail=str(exc),
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

    def require_admin(authorization: Optional[str]) -> Principal:
        principal = require_user(authorization)
        if principal.role != "admin":
            raise HTTPException(status_code=403, detail="需要管理员权限")
        return principal

    def require_course(
        authorization: Optional[str], course_id: str, action: str
    ) -> Principal:
        principal = require_user(authorization)
        if not access.can(principal, course_id, action):
            access.audit(
                principal,
                f"access.denied.{action}",
                course_id=course_id,
                details={"path": action},
            )
            raise HTTPException(status_code=403, detail="没有该课程的访问权限")
        return principal

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "backend": "llamaindex-faiss",
            "generation": get_generation_status(
                service.generator, resolve_if_missing=False
            ),
            "ocr": get_ocr_status(service.ocr, resolve_if_missing=False),
            "reranker": {
                "enabled": os.getenv("RAG_RERANKER_PROVIDER", "none").lower()
                not in {"", "none", "disabled"},
                "provider": os.getenv("RAG_RERANKER_PROVIDER", "none"),
                "model": os.getenv("RAG_RERANKER_MODEL", "BAAI/bge-reranker-base"),
                "candidate_count": int(os.getenv("RAG_RERANK_CANDIDATES", "12")),
            },
        }

    @app.get("/api/admin/status")
    def admin_status() -> dict:
        return {"configured": access.configured, "username": access.username}

    @app.post("/api/admin/login")
    def admin_login(request: AdminLoginRequest) -> dict:
        try:
            token = access.login(request.username, request.password)
        except PermissionError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        principal = access.require(f"Bearer {token}")
        return {
            "access_token": token,
            "token_type": "bearer",
            "expires_in": access.ttl_seconds,
            "username": principal.username,
            "role": principal.role,
        }

    @app.get("/api/courses", response_model=List[CourseResponse])
    def list_courses(
        teacher: Optional[str] = None,
        semester: Optional[str] = None,
        q: Optional[str] = None,
    ) -> List[dict]:
        return service.list_courses(teacher=teacher, semester=semester, query=q)

    @app.post(
        "/api/courses",
        response_model=CourseResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_course(
        request: CourseCreateRequest,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_admin(authorization)
        try:
            result = service.create_course(request.model_dump())
            access.audit(principal, "course.create", course_id=result["id"])
            return result
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail="课程 ID 已存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get(
        "/api/courses/{course_id}/documents",
        response_model=List[DocumentResponse],
    )
    def list_documents(
        course_id: str,
        authorization: Optional[str] = Header(default=None),
    ) -> List[dict]:
        principal = require_course(authorization, course_id, "read")
        try:
            documents = service.list_documents(course_id)
            access.audit(principal, "course.documents.list", course_id=course_id)
            return documents
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc

    @app.get("/api/courses/{course_id}/documents/{filename}")
    def open_document(
        course_id: str,
        filename: str,
        authorization: Optional[str] = Header(default=None),
        access_token: Optional[str] = Query(default=None),
    ) -> FileResponse:
        principal = require_course(
            authorization or (f"Bearer {access_token}" if access_token else None),
            course_id,
            "read",
        )
        try:
            path = service.get_document_path(course_id, filename)
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="资料不存在") from exc
        except UnsupportedDocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        access.audit(principal, "document.open", course_id=course_id, resource=filename)
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return FileResponse(
            path,
            media_type=media_type,
            filename=path.name,
            content_disposition_type="inline",
        )

    @app.get(
        "/api/courses/{course_id}/documents/{filename}/visuals",
        response_model=List[DocumentVisualResponse],
    )
    def document_visuals(
        course_id: str,
        filename: str,
        authorization: Optional[str] = Header(default=None),
    ) -> list[dict]:
        principal = require_course(authorization, course_id, "read")
        try:
            result = service.list_document_visuals(course_id, filename)
            access.audit(principal, "document.visuals.read", course_id=course_id, resource=filename)
            return result
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="资料不存在") from exc
        except UnsupportedDocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/agent/run", response_model=AgentResponse)
    def run_agent(
        request: AgentRequest,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_course(authorization, request.course_id, "read")
        try:
            result = study_agent.run(principal.username, request.course_id, request.message.strip())
            access.audit(
                principal,
                "agent.run",
                course_id=request.course_id,
                details={"tools": [item["name"] for item in result["tools_used"]]},
            )
            return result
        except GenerationNotConfiguredError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/api/courses/{course_id}/progress")
    def list_learning_progress(
        course_id: str,
        authorization: Optional[str] = Header(default=None),
    ) -> list[dict]:
        principal = require_course(authorization, course_id, "read")
        result = study_plans.list_progress(principal.username, course_id)
        access.audit(principal, "study.progress.list", course_id=course_id)
        return result

    @app.post("/api/courses/{course_id}/progress")
    def record_learning_progress(
        course_id: str,
        request: ProgressRequest,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_course(authorization, course_id, "read")
        try:
            result = study_plans.record_progress(
                principal.username,
                course_id,
                request.topic,
                request.mastery,
            )
            access.audit(
                principal,
                "study.progress.record",
                course_id=course_id,
                resource=request.topic,
                details={"mastery": request.mastery},
            )
            return result
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/courses/{course_id}/review-plan")
    def get_review_plan(
        course_id: str,
        authorization: Optional[str] = Header(default=None),
    ) -> Optional[dict]:
        principal = require_course(authorization, course_id, "read")
        result = study_plans.get_latest_plan(principal.username, course_id)
        access.audit(principal, "study.plan.read", course_id=course_id)
        return result

    @app.post("/api/courses/{course_id}/review-plan")
    def create_review_plan(
        course_id: str,
        request: ReviewPlanRequest,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_course(authorization, course_id, "read")
        try:
            result = study_plans.create_plan(
                principal.username,
                course_id,
                goal=request.goal,
                topics=request.topics,
                days=request.days,
                daily_minutes=request.daily_minutes,
            )
            access.audit(
                principal,
                "study.plan.create",
                course_id=course_id,
                details={"days": request.days, "topic_count": len(request.topics)},
            )
            return result
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/courses/{course_id}/documents/{filename}/reindex",
        response_model=DocumentResponse,
    )
    def reindex_document(
        course_id: str,
        filename: str,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_course(authorization, course_id, "write")
        try:
            result = service.reindex_document(course_id, filename)
            access.audit(principal, "document.reindex", course_id=course_id, resource=filename)
            return result
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="资料不存在") from exc
        except (UnsupportedDocumentError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete(
        "/api/courses/{course_id}/documents/{filename}",
        response_model=CourseResponse,
    )
    def delete_document(
        course_id: str,
        filename: str,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_course(authorization, course_id, "write")
        try:
            result = service.delete_document(course_id, filename)
            access.audit(principal, "document.delete", course_id=course_id, resource=filename)
            return result
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="资料不存在") from exc
        except UnsupportedDocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(
        request: ChatRequest,
        authorization: Optional[str] = Header(default=None),
    ) -> ChatResponse:
        principal = require_course(authorization, request.course_id, "read")
        try:
            activity.assert_generation_allowed(
                rate_limit_per_minute=int(
                    os.getenv("RAG_RATE_LIMIT_PER_MINUTE", "0")
                ),
                daily_token_budget=int(os.getenv("RAG_DAILY_TOKEN_BUDGET", "0")),
            )
            answer = service.ask(
                request.course_id,
                request.question.strip(),
                top_k=request.top_k,
            )
            access.audit(
                principal,
                "chat.ask",
                course_id=request.course_id,
                details={"question_length": len(request.question.strip())},
            )
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
        except GenerationNotConfiguredError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except GenerationRequestError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        except UsageLimitExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        try:
            conversation_id, message_id = activity.record_exchange(
                request.course_id,
                request.question.strip(),
                answer,
                conversation_id=request.conversation_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ChatResponse(
            answer=answer.text,
            grounded=answer.grounded,
            sources=[
                SourceResponse(
                    file_name=result.chunk.source,
                    page=result.chunk.page,
                    excerpt=result.chunk.text[:500],
                    score=round(result.score, 4),
                    formula_count=int(result.chunk.metadata.get("formula_count", "0")),
                    chart_count=int(result.chunk.metadata.get("chart_count", "0")),
                    visual_elements=[
                        item
                        for item in result.chunk.metadata.get("visual_elements", "").split(",")
                        if item
                    ],
                )
                for result in answer.sources
            ],
            conversation_id=conversation_id,
            message_id=message_id,
            generation=answer.generation,
        )

    @app.post("/api/chat/stream")
    def chat_stream(
        request: ChatRequest,
        authorization: Optional[str] = Header(default=None),
    ) -> StreamingResponse:
        principal = require_course(authorization, request.course_id, "read")
        try:
            sources = service.retrieve(
                request.course_id,
                request.question.strip(),
                top_k=request.top_k,
            )
            if sources:
                activity.assert_generation_allowed(
                    rate_limit_per_minute=int(
                        os.getenv("RAG_RATE_LIMIT_PER_MINUTE", "0")
                    ),
                    daily_token_budget=int(
                        os.getenv("RAG_DAILY_TOKEN_BUDGET", "0")
                    ),
                )
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
        except GenerationNotConfiguredError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except UsageLimitExceededError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc

        def events():
            source_payload = [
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
                for result in sources
            ]
            yield _sse("sources", {"grounded": bool(sources), "sources": source_payload})
            if not sources:
                answer = Answer(
                    text="当前课程资料中没有找到足够依据，无法可靠回答这个问题。",
                    sources=[],
                    grounded=False,
                )
                conversation_id, message_id = activity.record_exchange(
                    request.course_id,
                    request.question.strip(),
                    answer,
                    conversation_id=request.conversation_id,
                )
                access.audit(principal, "chat.stream.refusal", course_id=request.course_id)
                yield _sse(
                    "delta", {"text": answer.text}
                )
                yield _sse(
                    "done",
                    {
                        "conversation_id": conversation_id,
                        "message_id": message_id,
                        "grounded": False,
                        "generation": None,
                    },
                )
                return

            generator_instance = service.generator
            if not hasattr(generator_instance, "stream"):
                answer = service.ask(
                    request.course_id,
                    request.question.strip(),
                    top_k=request.top_k,
                )
                yield _sse("delta", {"text": answer.text})
                conversation_id, message_id = activity.record_exchange(
                    request.course_id,
                    request.question.strip(),
                    answer,
                    conversation_id=request.conversation_id,
                )
                access.audit(principal, "chat.stream", course_id=request.course_id)
                yield _sse(
                    "done",
                    {
                        "conversation_id": conversation_id,
                        "message_id": message_id,
                        "grounded": answer.grounded,
                        "generation": answer.generation,
                    },
                )
                return

            try:
                final = None
                for event in generator_instance.stream(request.question.strip(), sources):
                    if event.kind == "delta":
                        yield _sse("delta", {"text": event.text})
                    elif event.kind == "done":
                        final = event.result
                if final is None:
                    raise GenerationRequestError("模型流式 API 未返回完成事件")
                answer = Answer(
                    text=final.text,
                    sources=sources,
                    grounded=True,
                    generation=final.as_dict(),
                )
                conversation_id, message_id = activity.record_exchange(
                    request.course_id,
                    request.question.strip(),
                    answer,
                    conversation_id=request.conversation_id,
                )
                access.audit(principal, "chat.stream", course_id=request.course_id)
                yield _sse(
                    "done",
                    {
                        "conversation_id": conversation_id,
                        "message_id": message_id,
                        "grounded": True,
                        "generation": answer.generation,
                    },
                )
            except GenerationRequestError as exc:
                yield _sse("error", {"detail": str(exc)})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/metrics/usage")
    def usage_metrics() -> dict:
        return activity.usage_metrics()

    @app.get("/api/conversations")
    def list_conversations(
        course_id: Optional[str] = None,
        authorization: Optional[str] = Header(default=None),
    ) -> List[dict]:
        principal = require_user(authorization)
        if course_id:
            if not access.can(principal, course_id, "read"):
                raise HTTPException(status_code=403, detail="没有该课程的访问权限")
        rows = activity.list_conversations(course_id=course_id)
        access.audit(principal, "conversation.list", course_id=course_id)
        return rows

    @app.get("/api/conversations/{conversation_id}")
    def get_conversation(
        conversation_id: str,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        try:
            result = activity.get_conversation(conversation_id)
            principal = require_course(authorization, result["course_id"], "read")
            access.audit(principal, "conversation.read", course_id=result["course_id"], resource=conversation_id)
            return result
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="会话不存在") from exc

    @app.post("/api/feedback")
    def save_feedback(
        request: FeedbackRequest,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_user(authorization)
        try:
            result = activity.save_feedback(
                request.message_id, request.rating, request.comment
            )
            access.audit(principal, "feedback.save", resource=str(request.message_id))
            return result
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="回答不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/courses/{course_id}/reindex",
        response_model=CourseResponse,
    )
    def reindex(
        course_id: str,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_course(authorization, course_id, "write")
        try:
            result = service.rebuild(course_id)
            access.audit(principal, "course.reindex", course_id=course_id)
            return result
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/courses/{course_id}/documents",
        response_model=CourseResponse,
        status_code=status.HTTP_201_CREATED,
    )
    async def upload_document(
        course_id: str,
        file: UploadFile = File(...),
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_course(authorization, course_id, "write")
        try:
            content = await file.read()
            result = service.save_document(
                course_id,
                file.filename or "",
                content,
            )
            access.audit(principal, "document.upload", course_id=course_id, resource=file.filename or "")
            return result
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
        except (UnsupportedDocumentError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            await file.close()

    @app.patch(
        "/api/courses/{course_id}/documents/{filename}/review",
        response_model=DocumentResponse,
    )
    def review_document(
        course_id: str,
        filename: str,
        request: DocumentReviewRequest,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_course(authorization, course_id, "review")
        try:
            result = service.set_document_review_status(course_id, filename, request.status)
            access.audit(
                principal,
                "document.review",
                course_id=course_id,
                resource=filename,
                details={"status": request.status},
            )
            return result
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="资料不存在") from exc
        except (UnsupportedDocumentError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/courses/{course_id}/reindex/async",
        response_model=TaskResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def reindex_async(
        course_id: str,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_course(authorization, course_id, "write")
        try:
            service.get_course(course_id)
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
        task = tasks.submit(
            "reindex",
            lambda progress: service.rebuild(course_id, progress=progress),
            course_id,
        )
        access.audit(principal, "course.reindex.queued", course_id=course_id, resource=task["id"])
        return task

    @app.post(
        "/api/courses/{course_id}/documents/{filename}/reindex/async",
        response_model=TaskResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    def reindex_document_async(
        course_id: str,
        filename: str,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_course(authorization, course_id, "write")
        try:
            service.get_document_path(course_id, filename)
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="资料不存在") from exc
        except UnsupportedDocumentError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        def operation(progress):
            service.rebuild(course_id, progress=progress)
            return next(
                item
                for item in service.list_documents(course_id)
                if item["file_name"] == filename
            )

        task = tasks.submit(
            "document-reindex", operation, course_id, filename
        )
        access.audit(principal, "document.reindex.queued", course_id=course_id, resource=filename)
        return task

    @app.post(
        "/api/courses/{course_id}/documents/async",
        response_model=TaskResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def upload_document_async(
        course_id: str,
        file: UploadFile = File(...),
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_course(authorization, course_id, "write")
        try:
            content = await file.read()
            filename = file.filename or ""
            service.stage_document(course_id, filename, content)
            task = tasks.submit(
                "upload-index",
                lambda progress: service.rebuild(course_id, progress=progress),
                course_id,
                filename,
            )
            access.audit(principal, "document.upload.queued", course_id=course_id, resource=filename)
            return task
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
        except (UnsupportedDocumentError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            await file.close()

    @app.get("/api/tasks", response_model=List[TaskResponse])
    def list_tasks(
        course_id: Optional[str] = None,
        authorization: Optional[str] = Header(default=None),
    ) -> List[dict]:
        principal = require_user(authorization)
        if course_id:
            if not access.can(principal, course_id, "write"):
                raise HTTPException(status_code=403, detail="没有该课程的管理权限")
        elif principal.role != "admin":
            raise HTTPException(status_code=403, detail="查询全部任务需要管理员权限")
        return tasks.list(course_id=course_id)

    @app.get("/api/tasks/{task_id}", response_model=TaskResponse)
    def get_task(
        task_id: str,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_user(authorization)
        try:
            task = tasks.get(task_id)
            if not access.can(principal, task["course_id"], "write"):
                raise HTTPException(status_code=403, detail="没有该任务所属课程的管理权限")
            return task
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="任务不存在") from exc

    @app.get("/api/users")
    def list_users(authorization: Optional[str] = Header(default=None)) -> list[dict]:
        require_admin(authorization)
        return access.list_users()

    @app.post("/api/users", status_code=status.HTTP_201_CREATED)
    def create_user(
        request: UserCreateRequest,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_admin(authorization)
        try:
            result = access.create_user(request.username, request.password, request.role)
            access.audit(principal, "user.create", resource=request.username, details={"role": request.role})
            return result
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/courses/{course_id}/permissions")
    def list_course_permissions(
        course_id: str,
        authorization: Optional[str] = Header(default=None),
    ) -> list[dict]:
        require_admin(authorization)
        return access.list_permissions(course_id)

    @app.post("/api/courses/{course_id}/permissions", status_code=status.HTTP_201_CREATED)
    def grant_course_permission(
        course_id: str,
        request: CoursePermissionRequest,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_admin(authorization)
        try:
            result = access.grant_permission(course_id, request.username, request.role, principal.username)
            access.audit(
                principal,
                "permission.grant",
                course_id=course_id,
                resource=request.username,
                details={"role": request.role},
            )
            return result
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="用户不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.delete("/api/courses/{course_id}/permissions/{username}")
    def revoke_course_permission(
        course_id: str,
        username: str,
        authorization: Optional[str] = Header(default=None),
    ) -> dict:
        principal = require_admin(authorization)
        access.revoke_permission(course_id, username)
        access.audit(principal, "permission.revoke", course_id=course_id, resource=username)
        return {"course_id": course_id, "username": username, "revoked": True}

    @app.get("/api/audit-logs")
    def list_audit_logs(
        course_id: Optional[str] = None,
        action: Optional[str] = None,
        limit: int = 200,
        authorization: Optional[str] = Header(default=None),
    ) -> list[dict]:
        require_admin(authorization)
        return access.list_audit_logs(course_id=course_id, action=action, limit=limit)

    return app


app = create_app()


def _sse(event: str, data: dict) -> str:
    return (
        f"event: {event}\n"
        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    )
