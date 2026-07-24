import os
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .course_service import (
    CourseNotFoundError,
    CourseService,
    UnsupportedDocumentError,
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


class SourceResponse(BaseModel):
    file_name: str
    page: int
    excerpt: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    grounded: bool
    sources: List[SourceResponse]


def create_app(
    data_root: Optional[Path] = None,
    index_root: Optional[Path] = None,
    allowed_origins: Optional[List[str]] = None,
) -> FastAPI:
    backend_root = Path(__file__).resolve().parent.parent
    service = CourseService(
        data_root=data_root or backend_root / "data",
        index_root=index_root or backend_root / "index",
    )
    app = FastAPI(
        title="课程智答 API",
        description="基于 LlamaIndex 与 FAISS 的课程资料问答服务",
        version="0.2.0",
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
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "backend": "llamaindex-faiss"}

    @app.get("/api/courses", response_model=List[CourseResponse])
    def list_courses() -> List[dict]:
        return service.list_courses()

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        try:
            answer = service.ask(
                request.course_id,
                request.question.strip(),
                top_k=request.top_k,
            )
        except CourseNotFoundError as exc:
            raise HTTPException(status_code=404, detail="课程不存在") from exc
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
        )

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
