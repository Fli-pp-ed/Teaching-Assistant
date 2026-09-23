"""LangChain tool-calling agent scoped to one course and one user."""

from __future__ import annotations

import json
from typing import Any, Optional
from urllib.parse import urlsplit, urlunsplit

from .course_service import CourseService
from .llm import GenerationNotConfiguredError, Generator
from .study_plans import StudyPlanService


class CourseStudyAgent:
    def __init__(
        self,
        course_service: CourseService,
        study_plans: StudyPlanService,
        *,
        model: Any = None,
        max_steps: int = 8,
    ):
        self.course_service = course_service
        self.study_plans = study_plans
        self.model = model or self._resolve_model(course_service.generator)
        self.max_steps = max(2, min(int(max_steps), 16))

    def tools_for(self, username: str, course_id: str):
        try:
            from langchain_core.tools import tool
        except ImportError as exc:  # pragma: no cover - exercised in deployment
            raise GenerationNotConfiguredError(
                "Agent 需要安装 langchain 和 langchain-openai"
            ) from exc

        @tool
        def search_course_materials(query: str, top_k: int = 4) -> str:
            """Search the current course materials and return cited excerpts."""

            results = self.course_service.search(course_id, query, top_k=max(1, min(int(top_k), 8)))
            return json.dumps(
                [
                    {
                        "file_name": result.chunk.source,
                        "page": result.chunk.page,
                        "score": round(result.score, 4),
                        "excerpt": result.chunk.text[:800],
                        "visual_elements": result.chunk.metadata.get("visual_elements", ""),
                    }
                    for result in results
                ],
                ensure_ascii=False,
            )

        @tool
        def inspect_document_visuals(filename: str = "") -> str:
            """Inspect structured formulas and chart semantics in a course document."""

            documents = self.course_service.list_documents(course_id)
            names = [filename] if filename else [item["file_name"] for item in documents]
            payload = []
            for name in names:
                try:
                    payload.extend(self.course_service.list_document_visuals(course_id, name))
                except (FileNotFoundError, ValueError):
                    continue
            return json.dumps(payload, ensure_ascii=False)

        @tool
        def get_learning_progress() -> str:
            """Read the current user's mastery and next review dates for this course."""

            return json.dumps(self.study_plans.list_progress(username, course_id), ensure_ascii=False)

        @tool
        def create_review_plan(
            goal: str,
            topics: list[str],
            days: int = 7,
            daily_minutes: int = 30,
        ) -> str:
            """Create a spaced-repetition review plan for the current course."""

            return json.dumps(
                self.study_plans.create_plan(
                    username,
                    course_id,
                    goal=goal,
                    topics=topics,
                    days=days,
                    daily_minutes=daily_minutes,
                ),
                ensure_ascii=False,
            )

        return [
            search_course_materials,
            inspect_document_visuals,
            get_learning_progress,
            create_review_plan,
        ]

    def run(self, username: str, course_id: str, question: str) -> dict[str, Any]:
        if self.model is None:
            raise GenerationNotConfiguredError(
                "尚未配置支持工具调用的大模型，请设置 LLM_API_URL、LLM_API_KEY 和 LLM_MODEL"
            )
        try:
            from langchain.agents import create_agent
            from langchain_core.messages import AIMessage, ToolMessage
        except ImportError as exc:  # pragma: no cover - deployment guard
            raise GenerationNotConfiguredError(
                "Agent 需要安装 langchain 和 langchain-openai"
            ) from exc

        tools = self.tools_for(username, course_id)
        graph = create_agent(
            model=self.model,
            tools=tools,
            system_prompt=(
                "你是课程复习 Agent。只处理当前课程资料和当前用户的学习数据。"
                "需要事实时先调用搜索工具，需要公式或图表时调用视觉解析工具，"
                "需要安排复习时调用复习计划工具。不得访问或猜测其他课程、用户或任意文件。"
                "最终用中文回答，并明确区分资料证据、学习建议和不确定内容。"
            ),
        )
        result = graph.invoke(
            {"messages": [{"role": "user", "content": question}]},
            config={"recursion_limit": self.max_steps},
        )
        messages = result.get("messages", [])
        tool_runs = []
        for message in messages:
            if isinstance(message, ToolMessage):
                tool_runs.append(
                    {
                        "name": message.name,
                        "output": str(message.content)[:3000],
                    }
                )
        answer = ""
        for message in reversed(messages):
            if isinstance(message, AIMessage) and message.content:
                answer = _message_text(message.content)
                break
        if not answer:
            answer = "Agent 没有生成可用回答。"
        return {"answer": answer, "tools_used": tool_runs, "course_id": course_id}

    @staticmethod
    def _resolve_model(generator: Optional[Generator]):
        if generator is None:
            return None
        try:
            from langchain_openai import ChatOpenAI
        except ImportError:
            return None
        api_url = getattr(generator, "api_url", "")
        if not api_url:
            return None
        parsed = urlsplit(api_url)
        path = parsed.path
        if path.endswith("/chat/completions"):
            path = path[: -len("/chat/completions")]
        base_url = urlunsplit((parsed.scheme, parsed.netloc, path.rstrip("/"), "", ""))
        return ChatOpenAI(
            api_key=getattr(generator, "api_key", ""),
            base_url=base_url,
            model=getattr(generator, "model", ""),
            temperature=0,
            timeout=getattr(generator, "timeout", 45),
            max_retries=0,
            use_responses_api=False,
        )


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        ).strip()
    return str(content).strip()
