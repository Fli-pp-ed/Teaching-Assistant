import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from typing import Callable, Dict, Optional


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class TaskQueue:
    """Small in-process queue for long document/OCR/index operations."""

    def __init__(self, max_workers: int = 2):
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="rag-task")
        self._tasks: Dict[str, dict] = {}
        self._lock = threading.Lock()

    def submit(
        self,
        kind: str,
        operation: Callable[[Callable[[int, str], None]], object],
        course_id: str,
        file_name: Optional[str] = None,
    ) -> dict:
        task_id = uuid.uuid4().hex
        task = {
            "id": task_id,
            "kind": kind,
            "course_id": course_id,
            "file_name": file_name,
            "status": "queued",
            "progress": 0,
            "message": "等待处理",
            "result": None,
            "error": None,
            "created_at": _now(),
            "updated_at": _now(),
        }
        with self._lock:
            self._tasks[task_id] = task
        self._executor.submit(self._run, task_id, operation)
        return self.get(task_id)

    def _run(self, task_id: str, operation) -> None:
        self._update(task_id, status="running", progress=1, message="开始处理")

        def progress(value: int, message: str) -> None:
            self._update(
                task_id,
                progress=max(1, min(99, int(value))),
                message=message,
            )

        try:
            result = operation(progress)
            self._update(
                task_id,
                status="completed",
                progress=100,
                message="处理完成",
                result=result,
            )
        except Exception as exc:
            self._update(
                task_id,
                status="failed",
                progress=100,
                message="处理失败",
                error=str(exc),
            )

    def _update(self, task_id: str, **changes) -> None:
        with self._lock:
            self._tasks[task_id].update(changes)
            self._tasks[task_id]["updated_at"] = _now()

    def get(self, task_id: str) -> dict:
        with self._lock:
            if task_id not in self._tasks:
                raise KeyError(task_id)
            return deepcopy(self._tasks[task_id])

    def list(self, course_id: Optional[str] = None) -> list[dict]:
        with self._lock:
            tasks = list(self._tasks.values())
            if course_id:
                tasks = [task for task in tasks if task["course_id"] == course_id]
            return [deepcopy(task) for task in reversed(tasks)]
