import json

from app.ocr import OpenAICompatibleOCR, get_ocr_status, resolve_ocr


def test_ocr_is_opt_in_and_keeps_local_extension_point(tmp_path):
    missing = tmp_path / "missing.env"

    assert resolve_ocr(environment={}, env_file=missing) is None
    assert get_ocr_status(environment={}, env_file=missing) == {
        "enabled": False,
        "configured": False,
        "provider": "remote",
        "model": None,
    }

    extractor = resolve_ocr(
        environment={
            "OCR_ENABLED": "true",
            "OCR_PROVIDER": "local",
            "LOCAL_OCR_API_URL": "http://127.0.0.1:11434/v1/chat/completions",
            "LOCAL_OCR_MODEL": "local-vision-model",
        },
        env_file=missing,
    )
    assert extractor.provider == "local"
    assert extractor.model == "local-vision-model"


def test_remote_ocr_sends_an_openai_compatible_vision_request(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return json.dumps(
                {"choices": [{"message": {"content": "图中公式为 y=x+1"}}]}
            ).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr("app.ocr.urllib.request.urlopen", fake_urlopen)
    extractor = OpenAICompatibleOCR(
        api_url="https://vision.test/v1/chat/completions",
        api_key="secret",
        model="vision-model",
        provider="remote",
        timeout=18,
    )

    text = extractor(b"png-bytes", "image/png", "chapter.pptx 第 2 张")
    payload = json.loads(captured["request"].data.decode("utf-8"))

    assert text == "图中公式为 y=x+1"
    assert payload["model"] == "vision-model"
    assert payload["messages"][1]["content"][1]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )
    assert "chapter.pptx 第 2 张" in payload["messages"][1]["content"][0]["text"]
    assert captured["timeout"] == 18
