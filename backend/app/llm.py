import json
import os
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

from .models import SearchResult


@dataclass
class OpenAICompatibleGenerator:
    """Small adapter for providers exposing a chat-completions compatible API."""

    api_url: str
    api_key: str
    model: str
    timeout: int = 45

    @classmethod
    def from_env(cls) -> Optional["OpenAICompatibleGenerator"]:
        api_url = os.getenv("LLM_API_URL")
        api_key = os.getenv("LLM_API_KEY")
        model = os.getenv("LLM_MODEL")
        if not all((api_url, api_key, model)):
            return None
        return cls(api_url=api_url, api_key=api_key, model=model)

    def __call__(self, question: str, results: List[SearchResult]) -> str:
        context = "\n\n".join(
            f"[资料{index}：{result.chunk.source} 第{result.chunk.page}页]\n"
            f"{result.chunk.text}"
            for index, result in enumerate(results, start=1)
        )
        prompt = (
            "你是课程复习助手。只能根据给定资料回答，不得补充资料外的事实；"
            "若资料不足，明确说无法确认。回答简洁，并用[资料1]格式标注依据。\n\n"
            f"问题：{question}\n\n资料：\n{context}"
        )
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            self.api_url,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"].strip()
