import json
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app.course_service import CourseService
from app.study_agent import CourseStudyAgent
from app.study_plans import StudyPlanService


class ScriptedToolModel(BaseChatModel):
    step: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-model"

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.step += 1
        if self.step == 1:
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_course_materials",
                        "args": {"query": "监督学习", "top_k": 2},
                        "id": "call-search",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            message = AIMessage(content="监督学习使用带标签数据，并已依据课程资料完成检索。")
        return ChatResult(generations=[ChatGeneration(message=message)])


def test_langchain_agent_autonomously_calls_course_search_tool(tmp_path: Path):
    data_root = tmp_path / "data"
    course = data_root / "ai_intro"
    course.mkdir(parents=True)
    (course / "course.json").write_text(
        json.dumps({"id": "ai_intro", "name": "人工智能导论"}, ensure_ascii=False),
        encoding="utf-8",
    )
    (course / "lesson.txt").write_text("监督学习使用带标签数据训练模型。", encoding="utf-8")
    service = CourseService(data_root, tmp_path / "index", auto_configure=False)
    service.rebuild("ai_intro")
    plans = StudyPlanService(tmp_path / "activity.sqlite3")
    agent = CourseStudyAgent(service, plans, model=ScriptedToolModel())

    result = agent.run("alice", "ai_intro", "监督学习使用什么数据？")

    assert "带标签数据" in result["answer"]
    assert result["tools_used"][0]["name"] == "search_course_materials"
    assert "lesson.txt" in result["tools_used"][0]["output"]


def test_agent_exposes_only_scoped_learning_tools(tmp_path: Path):
    service = CourseService(tmp_path / "data", tmp_path / "index", auto_configure=False)
    plans = StudyPlanService(tmp_path / "activity.sqlite3")
    agent = CourseStudyAgent(service, plans, model=ScriptedToolModel())

    assert {tool.name for tool in agent.tools_for("alice", "course_a")} == {
        "search_course_materials",
        "inspect_document_visuals",
        "get_learning_progress",
        "create_review_plan",
    }
