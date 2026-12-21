import json

import pytest

from devfix_agent.providers import (
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderError,
    create_provider,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self.payload


def test_ollama_provider_uses_local_chat_api(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data)
        captured["timeout"] = timeout
        return FakeResponse({"message": {"content": "Local summary"}})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = OllamaProvider("http://localhost:11434/", "qwen2.5")
    assert provider.summarize("evidence") == "Local summary"
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["body"]["model"] == "qwen2.5"
    assert captured["body"]["messages"][1]["content"] == "evidence"
    assert "untrusted data" in captured["body"]["messages"][0]["content"]


def test_openai_compatible_provider_uses_chat_completions(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["auth"] = request.get_header("Authorization")
        captured["body"] = json.loads(request.data)
        return FakeResponse({"choices": [{"message": {"content": "API summary"}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = OpenAICompatibleProvider("http://localhost:9000/v1", "test-model", "test-secret")
    assert provider.summarize("evidence") == "API summary"
    assert captured["url"] == "http://localhost:9000/v1/chat/completions"
    assert captured["auth"] == "Bearer test-secret"
    assert captured["body"]["model"] == "test-model"
    assert "untrusted data" in captured["body"]["messages"][0]["content"]


def test_openai_provider_requires_key():
    provider = OpenAICompatibleProvider(api_key="")
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        provider.summarize("evidence")


def test_openai_default_model_is_provider_appropriate():
    provider = create_provider("openai", "llama3.2", None)
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.model == "gpt-4o-mini"
