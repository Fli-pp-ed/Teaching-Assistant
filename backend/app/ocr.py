import base64
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Optional, Protocol

from dotenv import dotenv_values


class OCRRequestError(RuntimeError):
    """The configured OCR/vision API failed or returned an invalid response."""


class OCRExtractor(Protocol):
    provider: str
    model: str

    def __call__(self, image_bytes: bytes, mime_type: str, context: str) -> str: ...


class OpenAICompatibleOCR:
    def __init__(
        self,
        api_url: str,
        api_key: str,
        model: str,
        provider: str = "remote",
        timeout: int = 45,
    ):
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.provider = provider
        self.timeout = timeout

    def __call__(self, image_bytes: bytes, mime_type: str, context: str) -> str:
        encoded = base64.b64encode(image_bytes).decode("ascii")
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是课程资料 OCR 助手。只转录图片中实际可见的文字、公式、"
                        "表格和图示标签；保持原有顺序，不补充图片中不存在的知识。"
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"请识别以下课程资料图片，来源：{context}",
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{mime_type};base64,{encoded}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
        }
        request = urllib.request.Request(
            self.api_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise OCRRequestError(f"OCR API 请求失败：{exc}") from exc

        try:
            text = str(body["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise OCRRequestError("OCR API 返回格式不兼容") from exc
        if not text:
            raise OCRRequestError("OCR API 返回了空结果")
        return text


def resolve_ocr(
    environment: Optional[Dict[str, str]] = None,
    env_file: Optional[Path] = None,
) -> Optional[OpenAICompatibleOCR]:
    env = _runtime_environment(environment, env_file)
    if env.get("OCR_ENABLED", "false").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return None

    provider = env.get("OCR_PROVIDER", "remote").strip().lower()
    timeout = int(env.get("OCR_TIMEOUT_SECONDS", "45"))
    if provider == "remote":
        api_url = env.get("OCR_API_URL", "").strip()
        api_key = env.get("OCR_API_KEY", "").strip()
        model = env.get("OCR_MODEL", "").strip()
        if not all((api_url, api_key, model)):
            return None
    elif provider == "local":
        api_url = env.get("LOCAL_OCR_API_URL", "").strip()
        api_key = env.get("LOCAL_OCR_API_KEY", "local").strip() or "local"
        model = env.get("LOCAL_OCR_MODEL", "").strip()
        if not all((api_url, model)):
            return None
    else:
        raise ValueError("OCR_PROVIDER 仅支持 remote 或 local")

    return OpenAICompatibleOCR(
        api_url=api_url,
        api_key=api_key,
        model=model,
        provider=provider,
        timeout=timeout,
    )


def get_ocr_status(
    extractor: Optional[OCRExtractor] = None,
    environment: Optional[Dict[str, str]] = None,
    env_file: Optional[Path] = None,
    resolve_if_missing: bool = True,
) -> dict:
    env = _runtime_environment(environment, env_file)
    enabled = env.get("OCR_ENABLED", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    resolved = (
        extractor
        if extractor is not None
        else (resolve_ocr(env, env_file=None) if resolve_if_missing else None)
    )
    return {
        "enabled": enabled,
        "configured": resolved is not None,
        "provider": resolved.provider if resolved else env.get("OCR_PROVIDER", "remote"),
        "model": resolved.model if resolved else None,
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
        values = {
            key: str(value)
            for key, value in dotenv_values(path).items()
            if value is not None
        }
        return {**values, **explicit}
    return explicit
