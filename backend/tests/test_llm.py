import io
import json
from urllib.error import HTTPError

import pytest

from app.llm import (
    GenerationResult,
    GenerationRequestError,
    OpenAICompatibleGenerator,
    get_generation_status,
    resolve_generator,
)
from app.models import Chunk, SearchResult


def clear_model_env(monkeypatch):
    for name in (
        "LLM_PROVIDER",
        "LLM_API_URL",
        "LLM_API_KEY",
        "LLM_MODEL",
        "LOCAL_LLM_API_URL",
        "LOCAL_LLM_API_KEY",
        "LOCAL_LLM_MODEL",
    ):
        monkeypatch.delenv(name, raising=False)


def test_default_generation_provider_is_remote_and_reports_missing_config(
    monkeypatch, tmp_path
):
    clear_model_env(monkeypatch)

    status = get_generation_status(
        environment={}, env_file=tmp_path / "missing.env"
    )

    assert status == {
        "provider": "remote",
        "configured": False,
        "model": None,
        "mode": "api",
    }


def test_remote_api_generator_requires_url_key_and_model(monkeypatch):
    clear_model_env(monkeypatch)
    monkeypatch.setenv("LLM_API_URL", "https://example.test/v1/chat/completions")
    monkeypatch.setenv("LLM_API_KEY", "secret")
    monkeypatch.setenv("LLM_MODEL", "course-model")

    generator = resolve_generator()

    assert generator.provider == "remote"
    assert generator.model == "course-model"


def test_generator_loads_backend_dotenv_without_overriding_process_env(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_PROVIDER=remote\n"
        "LLM_API_URL=https://dotenv.test/v1/chat/completions\n"
        "LLM_API_KEY=dotenv-secret\n"
        "LLM_MODEL=dotenv-model\n",
        encoding="utf-8",
    )

    generator = resolve_generator(environment={}, env_file=env_file)
    overridden = resolve_generator(
        environment={
            "LLM_PROVIDER": "remote",
            "LLM_API_URL": "https://process.test/v1/chat/completions",
            "LLM_API_KEY": "process-secret",
            "LLM_MODEL": "process-model",
        },
        env_file=env_file,
    )

    assert generator.api_url == "https://dotenv.test/v1/chat/completions"
    assert generator.model == "dotenv-model"
    assert overridden.api_url == "https://process.test/v1/chat/completions"
    assert overridden.model == "process-model"


def test_example_placeholders_are_not_reported_as_configured(tmp_path):
    generator = resolve_generator(
        environment={
            "LLM_PROVIDER": "remote",
            "LLM_API_URL": "https://your-provider.example/v1/chat/completions",
            "LLM_API_KEY": "replace-with-your-api-key",
            "LLM_MODEL": "your-model-name",
        },
        env_file=tmp_path / "missing.env",
    )

    assert generator is None


def test_local_provider_keeps_openai_compatible_extension_point(monkeypatch):
    clear_model_env(monkeypatch)
    monkeypatch.setenv("LLM_PROVIDER", "local")
    monkeypatch.setenv("LOCAL_LLM_API_URL", "http://127.0.0.1:11434/v1/chat/completions")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "local-course-model")

    generator = resolve_generator()

    assert generator.provider == "local"
    assert generator.api_key == "local"
    assert generator.model == "local-course-model"


def test_generator_sends_grounded_system_prompt_and_citations(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": "监督学习使用带标签数据。[资料1]"}}]}
            ).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr("app.llm.urllib.request.urlopen", fake_urlopen)
    generator = OpenAICompatibleGenerator(
        api_url="https://example.test/v1/chat/completions",
        api_key="secret",
        model="course-model",
        provider="remote",
        timeout=12,
    )
    result = SearchResult(
        Chunk("1", "lesson.pdf", 3, "监督学习使用带标签数据。"), 0.9
    )

    answer = generator.generate("监督学习用什么数据？", [result])
    payload = json.loads(captured["request"].data.decode("utf-8"))

    assert answer.text.endswith("[资料1]")
    assert answer.model == "course-model"
    assert answer.provider == "remote"
    assert answer.total_tokens is None
    assert captured["timeout"] == 12
    assert payload["messages"][0]["role"] == "system"
    assert "只能依据" in payload["messages"][0]["content"]
    assert "lesson.pdf 第3页" in payload["messages"][1]["content"]
    assert captured["request"].headers["Authorization"] == "Bearer secret"


def test_provider_http_error_is_converted_to_safe_generation_error(monkeypatch):
    def fake_urlopen(request, timeout):
        raise HTTPError(
            request.full_url,
            429,
            "rate limited",
            hdrs=None,
            fp=io.BytesIO(b'{"error":"too many requests"}'),
        )

    monkeypatch.setattr("app.llm.urllib.request.urlopen", fake_urlopen)
    generator = OpenAICompatibleGenerator(
        api_url="https://example.test/v1/chat/completions",
        api_key="secret",
        model="course-model",
        provider="remote",
    )

    with pytest.raises(GenerationRequestError, match="429"):
        generator(
            "问题",
            [SearchResult(Chunk("1", "lesson.pdf", 1, "资料"), 0.8)],
        )


def test_retry_recovers_from_temporary_server_error(monkeypatch):
    attempts = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps(
                {
                    "choices": [{"message": {"content": "可靠回答。[资料1]"}}],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 18,
                        "total_tokens": 138,
                    },
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout):
        attempts.append(request)
        if len(attempts) == 1:
            raise HTTPError(request.full_url, 503, "temporary", None, None)
        return Response()

    monkeypatch.setattr("app.llm.urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("app.llm.time.sleep", lambda seconds: None)
    generator = OpenAICompatibleGenerator(
        api_url="https://example.test/v1/chat/completions",
        api_key="secret",
        model="course-model",
        max_retries=2,
    )

    result = generator.generate(
        "问题", [SearchResult(Chunk("1", "lesson.pdf", 1, "资料"), 0.8)]
    )

    assert len(attempts) == 2
    assert result.retry_count == 1
    assert result.prompt_tokens == 120
    assert result.completion_tokens == 18
    assert result.total_tokens == 138
    assert result.latency_ms >= 0


def test_stream_parses_sse_chunks_and_final_usage(monkeypatch):
    class StreamResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def __iter__(self):
            events = [
                'data: {"choices":[{"delta":{"content":"监督学习"}}]}\n',
                'data: {"choices":[{"delta":{"content":"使用带标签数据。[资料1]"}}]}\n',
                'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":12,"total_tokens":112}}\n',
                "data: [DONE]\n",
            ]
            return iter(event.encode("utf-8") for event in events)

    monkeypatch.setattr(
        "app.llm.urllib.request.urlopen", lambda request, timeout: StreamResponse()
    )
    generator = OpenAICompatibleGenerator(
        api_url="https://example.test/v1/chat/completions",
        api_key="secret",
        model="course-model",
    )
    events = list(
        generator.stream(
            "问题", [SearchResult(Chunk("1", "lesson.pdf", 1, "资料"), 0.8)]
        )
    )

    assert [event.text for event in events if event.kind == "delta"] == [
        "监督学习",
        "使用带标签数据。[资料1]",
    ]
    final = events[-1]
    assert final.kind == "done"
    assert final.result.text == "监督学习使用带标签数据。[资料1]"
    assert final.result.total_tokens == 112
