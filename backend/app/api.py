import os
import json
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .activity_store import ActivityStore, UsageLimitExceededError
from .models import Answer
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


class FeedbackRequest(BaseModel):
    message_id: int
    rating: Literal["helpful", "unhelpful"]
    comment: str = Field(default="", max_length=500)


def create_app(
    data_root: Optional[Path] = None,
    index_root: Optional[Path] = None,
    activity_db: Optional[Path] = None,
    allowed_origins: Optional[List[str]] = None,
    generator: Optional[Generator] = None,
) -> FastAPI:
    backend_root = Path(__file__).resolve().parent.parent
    service = CourseService(
        data_root=data_root or backend_root / "data",
        index_root=index_root or backend_root / "index",
        generator=generator,
    )
    activity = ActivityStore(activity_db or backend_root / "runtime" / "activity.sqlite3")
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
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict:
        return {
            "status": "ok",
            "backend": "llamaindex-faiss",
            "generation": get_generation_status(service.generator),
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
    def create_course(request: CourseCreateRequest) -> dict:
        try:
            return service.create_course(request.model_dump())
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail="课程 ID 已存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get(
        "/api/courses/{course_id}/documents",
        response_model=List[DocumentResponse],
    )
    def list_documents(course_id: str) -> List[dict]:
        try:
            return service.list_documents(course_id)
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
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
                )
                for result in answer.sources
            ],
            conversation_id=conversation_id,
            message_id=message_id,
            generation=answer.generation,
        )

    @app.post("/api/chat/stream")
    def chat_stream(request: ChatRequest) -> StreamingResponse:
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
    def list_conversations(course_id: Optional[str] = None) -> List[dict]:
        return activity.list_conversations(course_id=course_id)

    @app.get("/api/conversations/{conversation_id}")
    def get_conversation(conversation_id: str) -> dict:
        try:
            return activity.get_conversation(conversation_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="会话不存在") from exc

    @app.post("/api/feedback")
    def save_feedback(request: FeedbackRequest) -> dict:
        try:
            return activity.save_feedback(
                request.message_id, request.rating, request.comment
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="回答不存在") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/courses/{course_id}/reindex",
        response_model=CourseResponse,
    )
    def reindex(course_id: str) -> dict:
        try:
            return service.rebuild(course_id)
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
    ) -> dict:
        try:
            content = await file.read()
            return service.save_document(
                course_id,
                file.filename or "",
                content,
            )
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
        except (UnsupportedDocumentError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            await file.close()

    return app


app = create_app()


def _sse(event: str, data: dict) -> str:
    return (
        f"event: {event}\n"
        f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    )
