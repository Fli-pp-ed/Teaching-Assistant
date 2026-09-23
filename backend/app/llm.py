import json
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Protocol

from dotenv import dotenv_values

from .models import SearchResult


class GenerationRequestError(RuntimeError):
    """The configured inference API failed or returned an invalid response."""


class GenerationNotConfiguredError(RuntimeError):
    """No usable generation provider is configured for the web application."""


class Generator(Protocol):
    provider: str
    model: str

    def __call__(self, question: str, results: List[SearchResult]) -> str: ...


@dataclass(frozen=True)
class GenerationResult:
    text: str
    provider: str
    model: str
    latency_ms: int
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    retry_count: int = 0

    def as_dict(self) -> dict:
        data = asdict(self)
        data.pop("text")
        return data


@dataclass(frozen=True)
class StreamEvent:
    kind: str
    text: str = ""
    result: Optional[GenerationResult] = None


@dataclass
class OpenAICompatibleGenerator:
    """Adapter shared by remote APIs and future local inference servers.

    Both modes use the OpenAI-compatible chat-completions contract. Switching
    from a hosted API to Ollama/vLLM therefore does not affect RAG retrieval,
    FastAPI handlers, or the frontend.
    """

    api_url: str
    api_key: str
    model: str
    provider: str = "remote"
    timeout: int = 45
    max_retries: int = 2
    retry_backoff: float = 0.5

    @classmethod
    def from_env(cls) -> Optional["OpenAICompatibleGenerator"]:
        return resolve_generator()

    def __call__(self, question: str, results: List[SearchResult]) -> str:
        return self.generate(question, results).text

    def generate(
        self, question: str, results: List[SearchResult]
    ) -> GenerationResult:
        started = time.perf_counter()
        request = self._build_request(question, results, stream=False)
        response_body = self._request_json(request)
        try:
            answer = str(response_body["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise GenerationRequestError("模型 API 返回了无法解析的响应") from exc
        answer = self._ensure_answer(answer, results)
        usage = response_body.get("usage") or {}
        return GenerationResult(
            text=answer,
            provider=self.provider,
            model=self.model,
            latency_ms=round((time.perf_counter() - started) * 1000),
            prompt_tokens=_optional_int(usage.get("prompt_tokens")),
            completion_tokens=_optional_int(usage.get("completion_tokens")),
            total_tokens=_optional_int(usage.get("total_tokens")),
            retry_count=self._last_retry_count,
        )

    def stream(
        self, question: str, results: List[SearchResult]
    ) -> Iterator[StreamEvent]:
        started = time.perf_counter()
        request = self._build_request(question, results, stream=True)
        response, retry_count = self._open_with_retry(request)
        parts: List[str] = []
        usage: dict = {}
        try:
            with response:
                for raw_line in response:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        event = json.loads(payload)
                    except json.JSONDecodeError as exc:
                        raise GenerationRequestError(
                            "模型流式 API 返回了无法解析的事件"
                        ) from exc
                    if event.get("usage"):
                        usage = event["usage"]
                    choices = event.get("choices") or []
                    delta = choices[0].get("delta", {}).get("content") if choices else None
                    if delta:
                        text = str(delta)
                        parts.append(text)
                        yield StreamEvent(kind="delta", text=text)
        except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
            raise GenerationRequestError("模型流式 API 连接中断") from exc

        answer = self._ensure_answer("".join(parts).strip(), results)
        yield StreamEvent(
            kind="done",
            result=GenerationResult(
                text=answer,
                provider=self.provider,
                model=self.model,
                latency_ms=round((time.perf_counter() - started) * 1000),
                prompt_tokens=_optional_int(usage.get("prompt_tokens")),
                completion_tokens=_optional_int(usage.get("completion_tokens")),
                total_tokens=_optional_int(usage.get("total_tokens")),
                retry_count=retry_count,
            ),
        )

    def _build_request(
        self, question: str, results: List[SearchResult], stream: bool
    ) -> urllib.request.Request:
        context = "\n\n".join(
            f"[资料{index}：{result.chunk.source} 第{result.chunk.page}页]\n"
            f"{result.chunk.text}"
            for index, result in enumerate(results, start=1)
        )
        request_data = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "你是课程复习助手。只能依据用户提供的课程资料回答，"
                            "不得补充资料外的事实。资料不足时必须明确说明无法确认。"
                            "每个事实后使用[资料1]、[资料2]格式标注依据，不得引用"
                            "未提供的资料编号。回答使用简洁、准确的中文。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"问题：{question}\n\n课程资料：\n{context}",
                    },
                ],
                "temperature": 0,
                "stream": stream,
            }
        if stream:
            request_data["stream_options"] = {"include_usage": True}
        payload = json.dumps(
            request_data,
            ensure_ascii=False,
        ).encode("utf-8")
        return urllib.request.Request(
            self.api_url,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json; charset=utf-8",
            },
            method="POST",
        )

    def _request_json(self, request: urllib.request.Request) -> dict:
        response, retry_count = self._open_with_retry(request)
        self._last_retry_count = retry_count
        try:
            with response:
                body = json.loads(response.read().decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise GenerationRequestError("模型 API 返回了无法解析的响应") from exc
        return body

    def _open_with_retry(
        self, request: urllib.request.Request
    ) -> tuple[object, int]:
        retry_count = 0
        while True:
            try:
                return urllib.request.urlopen(request, timeout=self.timeout), retry_count
            except urllib.error.HTTPError as exc:
                retryable = exc.code == 429 or 500 <= exc.code < 600
                if not retryable or retry_count >= self.max_retries:
                    raise GenerationRequestError(
                        f"模型 API 请求失败（HTTP {exc.code}）"
                    ) from exc
            except (urllib.error.URLError, socket.timeout, TimeoutError) as exc:
                if retry_count >= self.max_retries:
                    raise GenerationRequestError("模型 API 连接失败或请求超时") from exc
            retry_count += 1
            time.sleep(self.retry_backoff * (2 ** (retry_count - 1)))

    @staticmethod
    def _ensure_answer(answer: str, results: List[SearchResult]) -> str:
        if not answer:
            raise GenerationRequestError("模型 API 返回了空答案")
        if results and "[资料" not in answer:
            answer = f"{answer} [资料1]"
        return answer


def resolve_generator(
    environment: Optional[Dict[str, str]] = None,
    env_file: Optional[Path] = None,
) -> Optional[OpenAICompatibleGenerator]:
    env = _runtime_environment(environment, env_file)
    return _resolve_generator_from_env(env)


def _resolve_generator_from_env(
    env: Dict[str, str],
) -> Optional[OpenAICompatibleGenerator]:
    provider = env.get("LLM_PROVIDER", "remote").strip().lower()
    timeout = int(env.get("LLM_TIMEOUT_SECONDS", "45"))
    max_retries = int(env.get("LLM_MAX_RETRIES", "2"))

    if provider == "remote":
        api_url = env.get("LLM_API_URL", "").strip()
        api_key = env.get("LLM_API_KEY", "").strip()
        model = env.get("LLM_MODEL", "").strip()
        if not all((api_url, api_key, model)) or any(
            _is_placeholder(value) for value in (api_url, api_key, model)
        ):
            return None
        return OpenAICompatibleGenerator(
            api_url=api_url,
            api_key=api_key,
            model=model,
            provider="remote",
            timeout=timeout,
            max_retries=max_retries,
        )

    if provider == "local":
        api_url = env.get("LOCAL_LLM_API_URL", "").strip()
        model = env.get("LOCAL_LLM_MODEL", "").strip()
        api_key = env.get("LOCAL_LLM_API_KEY", "local").strip() or "local"
        if not all((api_url, model)):
            return None
        return OpenAICompatibleGenerator(
            api_url=api_url,
            api_key=api_key,
            model=model,
            provider="local",
            timeout=timeout,
            max_retries=max_retries,
        )

    raise ValueError("LLM_PROVIDER 仅支持 remote 或 local")


def get_generation_status(
    generator: Optional[Generator] = None,
    environment: Optional[Dict[str, str]] = None,
    env_file: Optional[Path] = None,
    resolve_if_missing: bool = True,
) -> dict:
    env = _runtime_environment(environment, env_file)
    resolved = (
        generator
        if generator is not None
        else (_resolve_generator_from_env(env) if resolve_if_missing else None)
    )
    provider = (
        resolved.provider
        if resolved is not None
        else env.get("LLM_PROVIDER", "remote").strip().lower()
    )
    return {
        "provider": provider,
        "configured": resolved is not None,
        "model": resolved.model if resolved is not None else None,
        "mode": "api",
    }


def _runtime_environment(
    environment: Optional[Dict[str, str]], env_file: Optional[Path]
) -> Dict[str, str]:
    explicit = dict(environment if environment is not None else os.environ)
    path = (
        Path(env_file)
        if env_file is not None
        else Path(__file__).resolve().parent.parent / ".env"
    )
    if path.is_file():
        file_values = {
            key: str(value)
            for key, value in dotenv_values(path).items()
            if value is not None
        }
        return {**file_values, **explicit}
    return explicit


def _is_placeholder(value: str) -> bool:
    lowered = value.lower()
    return any(
        marker in lowered
        for marker in ("your-provider", "replace-with", "your-model", "你的")
    )


def _optional_int(value: object) -> Optional[int]:
    return int(value) if value is not None else None
