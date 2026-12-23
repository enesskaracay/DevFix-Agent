import json
import socket
import urllib.error
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from io import BytesIO

import pytest

from devfix_agent.agent_tools import AgentToolbox
from devfix_agent.models import ConversationMessage, ToolCall
from devfix_agent.orchestrator import Agent
from devfix_agent.providers import (
    GeminiProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
    ProviderError,
    create_provider,
)
from devfix_agent.tools import ToolManager


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return self.payload


def http_error(status, body='{"error":{"message":"temporary failure"}}', headers=None):
    return urllib.error.HTTPError(
        "https://example.test",
        status,
        "request failed",
        headers or {},
        BytesIO(body.encode()),
    )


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


def test_ollama_tool_history_uses_native_tool_call_shape(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["body"] = json.loads(request.data)
        return FakeResponse({"message": {"content": "continued"}})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = OllamaProvider()
    provider.chat(
        [
            ConversationMessage(role="assistant", tool_calls=(
                ToolCall("read_file", {"path": "app.py"}, "call-1"),
            )),
            ConversationMessage(
                role="tool",
                tool_name="read_file",
                tool_call_id="call-1",
                content="file contents",
            ),
        ],
        tools=[],
        timeout=3,
    )
    messages = captured["body"]["messages"]
    assert messages[0]["tool_calls"] == [{
        "function": {"name": "read_file", "arguments": {"path": "app.py"}},
    }]
    assert messages[1] == {"role": "tool", "content": "file contents"}


def test_non_gemini_providers_keep_shared_tool_schemas(tmp_path, monkeypatch):
    toolbox = AgentToolbox(ToolManager(tmp_path), approved_commands=["python -m pytest"])
    expected_parameters = toolbox.definitions[0]["parameters"]
    captured = {}

    def fake_urlopen(request, timeout):
        captured["ollama"] = json.loads(request.data)
        return FakeResponse({"message": {"content": "ok"}})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    OllamaProvider().chat([], toolbox.definitions, timeout=3)
    assert captured["ollama"]["tools"][0]["function"]["parameters"] == expected_parameters

    def fake_openai_urlopen(request, timeout):
        captured["openai"] = json.loads(request.data)
        return FakeResponse({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_openai_urlopen)
    OpenAICompatibleProvider(api_key="test-key").chat([], toolbox.definitions, timeout=3)
    assert captured["openai"]["tools"][0]["function"]["parameters"] == expected_parameters


def test_ai_patch_tool_schema_is_supported_by_all_providers(tmp_path, monkeypatch):
    toolbox = AgentToolbox(ToolManager(tmp_path))
    expected = next(item for item in toolbox.definitions if item["name"] == "prepare_code_change")
    captured = {}

    def fake_urlopen(request, timeout):
        captured["gemini"] = json.loads(request.data)
        return FakeResponse({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    GeminiProvider(api_key="test-key").chat([], toolbox.definitions, timeout=3)
    gemini_tool = next(
        item for item in captured["gemini"]["tools"][0]["functionDeclarations"]
        if item["name"] == "prepare_code_change"
    )
    assert gemini_tool["parameters"]["properties"]["file_path"]["type"] == "STRING"
    assert gemini_tool["parameters"]["required"] == [
        "file_path", "old_text", "new_text", "rationale",
    ]

    def fake_ollama(request, timeout):
        captured["ollama"] = json.loads(request.data)
        return FakeResponse({"message": {"content": "ok"}})

    monkeypatch.setattr("urllib.request.urlopen", fake_ollama)
    OllamaProvider().chat([], toolbox.definitions, timeout=3)
    ollama_tool = next(
        item["function"] for item in captured["ollama"]["tools"]
        if item["function"]["name"] == "prepare_code_change"
    )
    assert ollama_tool["parameters"] == expected["parameters"]

    def fake_openai(request, timeout):
        captured["openai"] = json.loads(request.data)
        return FakeResponse({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_openai)
    OpenAICompatibleProvider(api_key="test-key").chat([], toolbox.definitions, timeout=3)
    openai_tool = next(
        item["function"] for item in captured["openai"]["tools"]
        if item["function"]["name"] == "prepare_code_change"
    )
    assert openai_tool["parameters"] == expected["parameters"]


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
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        OpenAICompatibleProvider(api_key="")


def test_openai_default_model_is_provider_appropriate(monkeypatch):
    monkeypatch.setenv("TEST_OPENAI_KEY", "test-key")
    provider = create_provider("openai", None, None, api_key_env="TEST_OPENAI_KEY")
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.model == "gpt-4o-mini"


def test_gemini_default_model_is_current_configurable_identifier(monkeypatch):
    monkeypatch.setenv("TEST_GEMINI_KEY", "test-key")
    provider = create_provider("gemini", None, None, api_key_env="TEST_GEMINI_KEY")
    assert isinstance(provider, GeminiProvider)
    assert provider.model == "gemini-3.5-flash-lite"
    assert create_provider(
        "gemini",
        "gemini-custom-model",
        None,
        api_key_env="TEST_GEMINI_KEY",
    ).model == "gemini-custom-model"


def test_gemini_uses_function_calling_api_and_environment_key(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["key"] = request.get_header("X-goog-api-key")
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return FakeResponse({
            "candidates": [{
                "content": {
                    "parts": [
                        {"functionCall": {"name": "read_file", "args": {"path": "app.py"}}}
                    ]
                }
            }]
        })

    monkeypatch.setenv("TEST_GEMINI_KEY", "not-a-real-key")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = GeminiProvider(
        "gemini-test",
        api_key_env="TEST_GEMINI_KEY",
        base_url="https://example.test",
    )
    turn = provider.chat(
        [ConversationMessage(role="system", content="System"),
         ConversationMessage(role="user", content="Investigate.")],
        [{"name": "read_file", "description": "Read a file", "parameters": {"type": "object"}}],
        timeout=12,
    )
    assert turn.tool_calls[0].name == "read_file"
    assert turn.tool_calls[0].arguments == {"path": "app.py"}
    assert captured["key"] == "not-a-real-key"
    assert captured["url"] == "https://example.test/v1beta/models/gemini-test:generateContent"
    assert "not-a-real-key" not in captured["url"]
    assert captured["payload"]["tools"][0]["functionDeclarations"][0]["name"] == "read_file"
    assert 11.9 < captured["timeout"] <= 12


def test_gemini_request_translates_actual_agent_tool_schemas(tmp_path, monkeypatch):
    captured = {}
    toolbox = AgentToolbox(ToolManager(tmp_path), approved_commands=["python -m pytest"])

    def fake_urlopen(request, timeout):
        captured["body"] = json.loads(request.data)
        return FakeResponse({"candidates": [{"content": {"parts": [{"text": "Ready."}]}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    GeminiProvider(api_key="test-key").chat(
        [ConversationMessage(role="user", content="Investigate.")],
        toolbox.definitions,
        timeout=3,
    )

    declarations = captured["body"]["tools"][0]["functionDeclarations"]
    assert [item["name"] for item in declarations] == [
        item["name"] for item in toolbox.definitions
    ]

    def assert_gemini_schema(value):
        if isinstance(value, dict):
            assert "additionalProperties" not in value
            if "type" in value:
                assert value["type"] == value["type"].upper()
            for item in value.values():
                assert_gemini_schema(item)
        elif isinstance(value, list):
            for item in value:
                assert_gemini_schema(item)

    assert_gemini_schema(declarations)
    run_check = next(item for item in declarations if item["name"] == "run_check")
    assert run_check["parameters"]["properties"]["command"]["enum"] == ["python -m pytest"]
    assert run_check["parameters"]["required"] == ["command"]


def test_gemini_requires_environment_key_and_supports_custom_name(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        GeminiProvider()
    monkeypatch.setenv("MY_GEMINI_CREDENTIAL", "value")
    assert GeminiProvider(api_key_env="MY_GEMINI_CREDENTIAL").api_key == "value"


def test_gemini_malformed_response_is_explicit(monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda *_args, **_kwargs: FakeResponse({"candidates": []}))
    provider = GeminiProvider(api_key="test-key")
    with pytest.raises(ProviderError, match="no response candidates"):
        provider.chat([], [], timeout=1)


def test_gemini_converts_tool_result_history_for_next_model_turn(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        return FakeResponse({
            "candidates": [{
                "content": {"parts": [{"text": "Based on the file, here is the finding."}]}
            }]
        })

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    provider = GeminiProvider(api_key="test-key")
    provider.chat(
        [
            ConversationMessage(role="system", content="Instructions"),
            ConversationMessage(role="user", content="Inspect."),
            ConversationMessage(
                role="assistant",
                tool_calls=(
                    ToolCall(
                        name="read_file",
                        arguments={"path": "app.py"},
                        call_id="call-1",
                    ),
                ),
            ),
            ConversationMessage(
                role="tool",
                tool_name="read_file",
                tool_call_id="call-1",
                content="Untrusted contents",
            ),
        ],
        tools=[],
        timeout=3,
    )
    contents = captured["payload"]["contents"]
    assert contents[-2]["role"] == "model"
    assert contents[-2]["parts"][0]["functionCall"]["name"] == "read_file"
    assert contents[-1]["role"] == "user"
    assert contents[-1]["parts"][0]["functionResponse"]["response"]["result"] == "Untrusted contents"


def test_gemini_groups_multiple_function_results_into_one_user_turn(monkeypatch):
    captured = {}

    def fake_urlopen(request, timeout):
        captured["payload"] = json.loads(request.data)
        return FakeResponse({"candidates": [{"content": {"parts": [{"text": "done"}]}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    GeminiProvider(api_key="test-key").chat(
        [
            ConversationMessage(role="assistant", tool_calls=(
                ToolCall("read_file", {"path": "a.py"}, "one"),
                ToolCall("read_file", {"path": "b.py"}, "two"),
            )),
            ConversationMessage(role="tool", tool_name="read_file", content="A"),
            ConversationMessage(role="tool", tool_name="read_file", content="B"),
        ],
        tools=[],
        timeout=3,
    )
    contents = captured["payload"]["contents"]
    assert len(contents) == 2
    assert contents[1]["role"] == "user"
    assert [part["functionResponse"]["response"]["result"] for part in contents[1]["parts"]] == ["A", "B"]


def test_gemini_agent_preserves_each_thought_signature_across_tool_turns(tmp_path, monkeypatch):
    (tmp_path / "requirements.txt").write_text("pytest\n", encoding="utf-8")
    signatures = ["opaque-signature-from-first-turn", "second-signature-is-also-exact"]
    responses = iter([
        {"candidates": [{
            "content": {"role": "model", "parts": [{
                "functionCall": {"name": "inspect_project", "args": {}},
                "thoughtSignature": signatures[0],
            }]},
        }]},
        {"candidates": [{
            "content": {"role": "model", "parts": [{
                "functionCall": {"name": "read_file", "args": {"path": "requirements.txt"}},
                "thoughtSignature": signatures[1],
            }]},
        }]},
        {"candidates": [{
            "content": {"role": "model", "parts": [{"text": "The dependency is missing."}]},
        }]},
    ])
    request_bodies = []

    def fake_urlopen(request, timeout):
        request_bodies.append(json.loads(request.data))
        return FakeResponse(next(responses))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    report, _ = Agent(
        str(tmp_path),
        GeminiProvider(api_key="test-key"),
        max_steps=3,
    ).run(error_text="ModuleNotFoundError: No module named 'yaml'")

    assert report.agent_status == "completed"
    assert [tool.name for tool in report.tool_uses] == ["inspect_project", "read_file"]
    assert len(request_bodies) == 3
    for request_index, expected_signature in enumerate(signatures, start=1):
        echoed_call_parts = [
            part
            for content in request_bodies[request_index]["contents"]
            for part in content.get("parts", [])
            if "functionCall" in part
        ]
        assert echoed_call_parts[request_index - 1]["thoughtSignature"] == expected_signature
        assert echoed_call_parts[request_index - 1]["functionCall"]["name"] == (
            "inspect_project" if request_index == 1 else "read_file"
        )


def test_gemini_quota_error_is_reported_without_key_leak(monkeypatch):
    error = urllib.error.HTTPError(
        "https://example.test",
        429,
        "Too Many Requests",
        {},
        None,
    )
    error.read = lambda: b'{"error":{"message":"quota exceeded"}}'
    monkeypatch.setattr("urllib.request.urlopen", lambda *_args, **_kwargs: (_ for _ in ()).throw(error))
    provider = GeminiProvider(api_key="secret-value")
    with pytest.raises(ProviderError, match="HTTP 429.*quota exceeded") as caught:
        provider.chat([], [], timeout=1)
    assert "secret-value" not in str(caught.value)


def test_provider_retries_503_with_bounded_exponential_backoff(monkeypatch):
    responses = iter([
        http_error(503),
        http_error(503),
        FakeResponse({"candidates": [{"content": {"parts": [{"text": "ready"}]}}]}),
    ])
    calls = []
    delays = []

    def fake_urlopen(request, timeout):
        calls.append(timeout)
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("devfix_agent.providers.time.sleep", delays.append)
    turn = GeminiProvider(api_key="test-key").chat([], [], timeout=10)

    assert turn.text == "ready"
    assert len(calls) == 3
    assert delays == [0.5, 1.0]


def test_provider_honors_retry_after_within_total_timeout(monkeypatch):
    clock = [0.0]
    delays = []
    calls = []
    responses = iter([
        http_error(429, headers={"Retry-After": "2"}),
        FakeResponse({"candidates": [{"content": {"parts": [{"text": "ready"}]}}]}),
    ])

    def fake_urlopen(request, timeout):
        calls.append(timeout)
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    def fake_sleep(delay):
        delays.append(delay)
        clock[0] += delay

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("devfix_agent.providers.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("devfix_agent.providers.time.sleep", fake_sleep)
    turn = GeminiProvider(api_key="test-key").chat([], [], timeout=5)

    assert turn.text == "ready"
    assert delays == [2]
    assert calls == [5, 3]


@pytest.mark.parametrize("status", [400, 403, 404])
def test_provider_does_not_retry_permanent_http_errors(monkeypatch, status):
    calls = []

    def fake_urlopen(*_args, **_kwargs):
        calls.append(1)
        raise http_error(status)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("devfix_agent.providers.time.sleep", lambda _delay: pytest.fail("unexpected retry"))
    with pytest.raises(ProviderError, match=f"HTTP {status}"):
        GeminiProvider(api_key="test-key").chat([], [], timeout=10)
    assert len(calls) == 1


def test_provider_retries_transient_connection_reset(monkeypatch):
    calls = []

    def fake_urlopen(*_args, **_kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.URLError(ConnectionResetError("connection reset"))
        return FakeResponse({"candidates": [{"content": {"parts": [{"text": "ready"}]}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("devfix_agent.providers.time.sleep", lambda _delay: None)
    turn = GeminiProvider(api_key="test-key").chat([], [], timeout=10)
    assert turn.text == "ready"
    assert len(calls) == 2


def test_provider_retries_timeout_within_remaining_request_budget(monkeypatch):
    clock = [0.0]
    calls = []
    delays = []

    def fake_urlopen(_request, timeout):
        calls.append(timeout)
        if len(calls) == 1:
            raise socket.timeout("temporary timeout")
        return FakeResponse({"candidates": [{"content": {"parts": [{"text": "ready"}]}}]})

    def fake_sleep(delay):
        delays.append(delay)
        clock[0] += delay

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("devfix_agent.providers.time.monotonic", lambda: clock[0])
    monkeypatch.setattr("devfix_agent.providers.time.sleep", fake_sleep)
    turn = GeminiProvider(api_key="test-key").chat([], [], timeout=5)

    assert turn.text == "ready"
    assert len(calls) == 2
    assert delays == [0.5]
    assert calls == [5, 4.5]


def test_retry_after_beyond_total_timeout_does_not_retry(monkeypatch):
    clock = [0.0]
    calls = []

    def fake_urlopen(*_args, **_kwargs):
        calls.append(1)
        raise http_error(429, headers={"Retry-After": "5"})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("devfix_agent.providers.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "devfix_agent.providers.time.sleep",
        lambda delay: clock.__setitem__(0, clock[0] + delay),
    )
    with pytest.raises(ProviderError, match="HTTP 429"):
        GeminiProvider(api_key="test-key").chat([], [], timeout=2)
    assert len(calls) == 1


def test_provider_parses_http_date_retry_after():
    retry_at = datetime.now(timezone.utc) + timedelta(seconds=3)
    header = format_datetime(retry_at, usegmt=True)
    from devfix_agent.providers import _retry_after_seconds

    assert 2 <= _retry_after_seconds({"Retry-After": header}) <= 4


def test_provider_retries_do_not_repeat_tool_execution(monkeypatch, tmp_path):
    responses = iter([
        http_error(503),
        FakeResponse({
            "candidates": [{
                "content": {"parts": [{
                    "functionCall": {
                        "name": "run_check",
                        "args": {"command": "python -m pytest"},
                    },
                }]},
            }]
        }),
        FakeResponse({"candidates": [{"content": {"parts": [{"text": "The check passed."}]}}]}),
    ])
    requests = []
    tool_runs = []

    def fake_urlopen(request, timeout):
        requests.append(request)
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("devfix_agent.providers.time.sleep", lambda _delay: None)
    monkeypatch.setattr(
        ToolManager,
        "run",
        lambda _tools, command: (tool_runs.append(command) or 0, "passed", ""),
    )
    report, _ = Agent(
        str(tmp_path),
        GeminiProvider(api_key="test-key"),
    ).run(
        error_text="Check the test result.",
        commands=["python -m pytest"],
    )

    assert report.agent_status == "completed"
    assert len(requests) == 3
    assert tool_runs == ["python -m pytest"]


def test_retry_error_redacts_provider_key(monkeypatch):
    calls = []
    secret = "private-provider-secret"
    body = json.dumps({"error": {"message": f"API_KEY={secret}; overloaded"}})

    def fake_urlopen(*_args, **_kwargs):
        calls.append(1)
        raise http_error(503, body)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    monkeypatch.setattr("devfix_agent.providers.time.sleep", lambda _delay: None)
    with pytest.raises(ProviderError) as caught:
        GeminiProvider(api_key=secret).chat([], [], timeout=10)
    assert len(calls) == 3
    assert secret not in str(caught.value)
