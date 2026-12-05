import json
from unittest.mock import Mock

import pytest

from datapilot import ollama_local
from datapilot.probe import calculate_mean, run_probe


VALUES = [4, 8, 15, 16, 23, 42]


def tool_call(name="calculate_mean", arguments=None):
    if arguments is None:
        arguments = {"values": VALUES.copy()}
    return {"function": {"name": name, "arguments": arguments}}


def test_calculate_mean_accepts_integers_and_floats():
    assert calculate_mean({"values": [1, 2.5, -2]}) == {"mean": 0.5, "count": 3}


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"values": []},
        {"values": [0] * 101},
        {"values": (1, 2)},
        {"values": [True]},
        {"values": ["1"]},
        {"values": [float("nan")]},
        {"values": [float("inf")]},
        {"values": [1], "extra": 2},
    ],
)
def test_calculate_mean_rejects_invalid_arguments(arguments):
    with pytest.raises(ValueError):
        calculate_mean(arguments)


def test_run_probe_executes_tool_and_returns_model_answer():
    request = {"role": "assistant", "content": "", "tool_calls": [tool_call()]}
    answer = "The mean of the six values is 18."
    chat = Mock(side_effect=[request, {"role": "assistant", "content": answer}])

    result = run_probe("local-model", chat=chat)

    assert result == {
        "model": "local-model",
        "tool": "calculate_mean",
        "arguments": {"values": VALUES},
        "result": {"mean": 18, "count": 6},
        "answer": answer,
    }
    assert chat.call_count == 2
    first_model, first_messages, first_tools = chat.call_args_list[0].args
    second_model, second_messages, second_tools = chat.call_args_list[1].args
    assert first_model == second_model == "local-model"
    assert first_messages[-1]["role"] == "user"
    assert first_tools[0]["function"]["name"] == "calculate_mean"
    assert second_tools == []
    assert second_messages[1] == request
    assert second_messages[2]["role"] == "tool"
    assert json.loads(second_messages[2]["content"]) == {"mean": 18, "count": 6}


@pytest.mark.parametrize(
    "calls",
    [
        [],
        [tool_call(), tool_call()],
        [tool_call(name="invented_tool")],
        [tool_call(arguments={"values": [18]})],
        [tool_call(arguments={"values": [True]})],
    ],
    ids=["prose-only", "multiple-calls", "unknown-tool", "different-data", "invalid-data"],
)
def test_run_probe_rejects_invalid_tool_requests(calls):
    chat = Mock(
        return_value={"role": "assistant", "content": "The mean is 18.", "tool_calls": calls}
    )

    with pytest.raises((ValueError, RuntimeError)):
        run_probe("local-model", chat=chat)

    assert chat.call_count == 1


@pytest.mark.parametrize("answer", ["The mean is 17.", "I calculated the mean."])
def test_run_probe_rejects_final_answer_without_correct_mean(answer):
    chat = Mock(
        side_effect=[
            {"role": "assistant", "content": "", "tool_calls": [tool_call()]},
            {"role": "assistant", "content": answer},
        ]
    )

    with pytest.raises((ValueError, RuntimeError)):
        run_probe("local-model", chat=chat)

    assert chat.call_count == 2


@pytest.mark.parametrize("details", [
    {"remote_model": "upstream", "capabilities": ["tools"]},
    {"remote_host": "https://example.invalid", "capabilities": ["tools"]},
    {"capabilities": ["completion"]},
])
def test_local_preflight_rejects_remote_and_unsupported_models(monkeypatch, details):
    responses = Mock(side_effect=[{"models": [{"name": "alias"}]}, details])
    monkeypatch.setattr(ollama_local, "request_json", responses)
    with pytest.raises(RuntimeError):
        ollama_local.verify_model("alias")
    assert [c.args[0] for c in responses.call_args_list] == ["/api/tags", "/api/show"]
