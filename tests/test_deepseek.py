import json
from unittest.mock import Mock

import httpx
import pytest

from datapilot import deepseek, ollama_local


TEST_KEY = "test-credential-placeholder"
MESSAGES = [{"role": "user", "content": "Summarize the amount column."}]
TOOLS = [{"type": "function", "function": {
    "name": "column_statistics", "parameters": {"type": "object"},
}}]


@pytest.fixture
def unused_clients(monkeypatch):
    sdk = Mock(side_effect=AssertionError("The SDK client must not be initialized."))
    transport = Mock(side_effect=AssertionError("The HTTP client must not be initialized."))
    monkeypatch.setattr(deepseek, "OpenAI", sdk)
    monkeypatch.setattr(deepseek, "_http_client", transport)
    return sdk, transport


@pytest.mark.parametrize("consent", [False, None, 1, "yes"])
def test_deepseek_requires_explicit_consent_before_creating_clients(monkeypatch, unused_clients, consent):
    monkeypatch.setenv("DEEPSEEK_API_KEY", TEST_KEY)

    with pytest.raises(PermissionError, match="consent"):
        deepseek.DeepSeekProvider(consent=consent)

    for client in unused_clients:
        client.assert_not_called()


@pytest.mark.parametrize("key", [None, " \t "])
def test_deepseek_requires_api_key_before_creating_clients(monkeypatch, unused_clients, key):
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    if key is None:
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    else:
        monkeypatch.setenv("DEEPSEEK_API_KEY", key)

    provider = deepseek.DeepSeekProvider(consent=True)
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        provider.chat(MESSAGES, TOOLS, 5)

    for client in unused_clients:
        client.assert_not_called()


def _mock_transport(monkeypatch, *replies):
    pending = iter(replies)
    requests = []

    def respond(request):
        requests.append(request)
        response = next(pending, None)
        assert response is not None, "The provider made an unexpected additional request."
        return response

    def client_factory(*args, **kwargs):
        return httpx.Client(transport=httpx.MockTransport(respond), trust_env=False, follow_redirects=False)

    monkeypatch.setenv("DEEPSEEK_API_KEY", TEST_KEY)
    monkeypatch.setattr(deepseek, "_http_client", client_factory)
    return requests


def _completion(message, finish_reason):
    return httpx.Response(200, json={
        "id": "test-completion", "object": "chat.completion", "created": 1, "model": "deepseek-flash",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
    })


def test_deepseek_round_trips_native_tool_ids_and_argument_strings(monkeypatch):
    raw_arguments = '{"column": "amount"}'
    native_call = {
        "id": "call-amount", "type": "function",
        "function": {"name": "column_statistics", "arguments": raw_arguments},
    }
    requests = _mock_transport(
        monkeypatch,
        _completion({"role": "assistant", "content": None, "tool_calls": [native_call]}, "tool_calls"),
        _completion({"role": "assistant", "content": "The mean amount is 12."}, "stop"),
    )
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    provider = deepseek.DeepSeekProvider(consent=True)

    assistant = provider.chat(MESSAGES, TOOLS, 5)
    assert provider.is_cloud is True
    assert provider.model == deepseek.DEFAULT_DEEPSEEK_MODEL
    assert assistant["tool_calls"][0] == native_call
    assert provider.calls(assistant) == [("call-amount", "column_statistics", {"column": "amount"})]
    feedback = provider.feedback("call-amount", "column_statistics", '{"mean":12}')
    assert feedback == {"role": "tool", "tool_call_id": "call-amount", "content": '{"mean":12}'}

    final = provider.chat([*MESSAGES, assistant, feedback], TOOLS, 5)

    assert final["content"] == "The mean amount is 12."
    assert provider.calls(final) == []
    assert len(requests) == 2
    for request in requests:
        assert request.method == "POST"
        assert request.url.scheme == "https" and request.url.host == "api.deepseek.com"
        assert request.url.path.endswith("/chat/completions")
        assert request.headers["Authorization"] == f"Bearer {TEST_KEY}"
        payload = json.loads(request.content)
        assert payload["model"] == provider.model
        assert payload["tools"] == TOOLS
        assert TEST_KEY not in request.content.decode()
    sent_messages = json.loads(requests[1].content)["messages"]
    assert sent_messages[1]["tool_calls"] == [native_call]
    assert sent_messages[2] == feedback


@pytest.mark.parametrize("status", [401, 429, 500])
def test_deepseek_request_failure_does_not_retry_or_fall_back(monkeypatch, status):
    provider_error = "private response text from the provider"
    requests = _mock_transport(monkeypatch, httpx.Response(status, json={"error": {"message": provider_error}}))
    local = Mock(side_effect=AssertionError("The DeepSeek provider must not call Ollama."))
    monkeypatch.setattr(ollama_local, "chat", local)

    with pytest.raises(RuntimeError, match="DeepSeek") as err:
        deepseek.DeepSeekProvider("deepseek-v4-pro", consent=True).chat(MESSAGES, TOOLS, 5)

    assert len(requests) == 1
    assert json.loads(requests[0].content)["model"] == "deepseek-v4-pro"
    assert provider_error not in str(err.value)
    assert TEST_KEY not in str(err.value)
    local.assert_not_called()
