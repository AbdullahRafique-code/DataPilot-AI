from unittest.mock import Mock, call

import pytest

from datapilot import ollama_local, providers
from datapilot.providers import OllamaProvider


def _native_call(name="dataset_profile", arguments=None, **fields):
    return {"function": {"name": name, "arguments": {} if arguments is None else arguments}, **fields}


def test_provider_preserves_ids_and_native_tool_feedback():
    provider = OllamaProvider()
    message = {
        "role": "assistant",
        "tool_calls": [_native_call(), _native_call("column_stats", {"column": "price"}, id="call-α")],
    }

    assert provider.calls(message) == [
        (None, "dataset_profile", {}),
        ("call-α", "column_stats", {"column": "price"}),
    ]
    assert provider.feedback(None, "dataset_profile", "{}") == {
        "role": "tool", "tool_name": "dataset_profile", "content": "{}",
    }
    assert provider.feedback("call-α", "column_stats", "{}") == {
        "role": "tool", "tool_name": "column_stats", "content": "{}", "tool_call_id": "call-α",
    }
    assert provider.calls({"role": "assistant", "content": "Done"}) == []
    assert provider.calls({"role": "assistant", "tool_calls": []}) == []


@pytest.mark.parametrize("message", [
    {"role": "user", "tool_calls": [_native_call()]},
    {"role": "assistant", "tool_calls": None},
    {"role": "assistant", "tool_calls": {}},
    {"role": "assistant", "tool_calls": ["tool"]},
    {"role": "assistant", "tool_calls": [_native_call(type="other")]},
    {"role": "assistant", "tool_calls": [{"function": []}]},
    {"role": "assistant", "tool_calls": [_native_call(name=" ")]},
    {"role": "assistant", "tool_calls": [_native_call(arguments="{}")]},
    {"role": "assistant", "tool_calls": [_native_call(arguments={1: "bad key"})]},
    {"role": "assistant", "tool_calls": [_native_call(id=4)]},
    {"role": "assistant", "tool_calls": [_native_call(id="")]},
    {"role": "assistant", "tool_calls": [_native_call(id="same"), _native_call(id="same")]},
])
def test_provider_rejects_malformed_native_calls(message):
    with pytest.raises(ValueError, match="Ollama tool call"):
        OllamaProvider().calls(message)


def test_provider_checks_local_model_before_each_chat(monkeypatch):
    provider = OllamaProvider()
    messages = [{"role": "user", "content": "Summarize the dataset"}]
    tools = [{"type": "function", "function": {"name": "dataset_profile"}}]
    assistant = {"role": "assistant", "content": "Done"}
    local = Mock()
    local.chat.return_value = assistant
    monkeypatch.setattr(providers, "monotonic", Mock(side_effect=[0, 1, 2, 4]))
    monkeypatch.setattr(ollama_local, "verify_model", local.verify_model)
    monkeypatch.setattr(ollama_local, "chat", local.chat)

    assert provider.model == "gemma4:e4b"
    assert provider.is_cloud is False
    assert provider.chat(messages, tools, 12) is assistant
    assert provider.chat(messages, tools, 12) is assistant

    assert local.mock_calls == [
        call.verify_model("gemma4:e4b", timeout=12),
        call.chat("gemma4:e4b", messages, tools, timeout=11, max_tokens=400),
        call.verify_model("gemma4:e4b", timeout=12),
        call.chat("gemma4:e4b", messages, tools, timeout=10, max_tokens=400),
    ]


def test_provider_does_not_infer_when_model_verification_fails(monkeypatch):
    provider = OllamaProvider("different:model")
    verify = Mock(side_effect=RuntimeError("This model lacks local weights"))
    infer = Mock()
    monkeypatch.setattr(ollama_local, "verify_model", verify)
    monkeypatch.setattr(ollama_local, "chat", infer)

    with pytest.raises(RuntimeError, match="local weights"):
        provider.chat([], [], 10)
    verify.assert_called_once_with("different:model", timeout=10)
    infer.assert_not_called()


def test_provider_does_not_infer_after_preflight_consumes_deadline(monkeypatch):
    infer = Mock()
    monkeypatch.setattr(providers, "monotonic", Mock(side_effect=[5, 10]))
    monkeypatch.setattr(ollama_local, "verify_model", Mock())
    monkeypatch.setattr(ollama_local, "chat", infer)

    with pytest.raises(TimeoutError, match="timed out"):
        OllamaProvider().chat([], [], 4)
    infer.assert_not_called()
