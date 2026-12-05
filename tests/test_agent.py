from copy import deepcopy
import json

import pandas as pd
import pytest

from datapilot.agent import run_agent


class FakeProvider:
    model = "offline-test-model"
    is_cloud = False

    def __init__(self, *replies):
        self.replies = iter(replies)
        self.requests = []

    def chat(self, messages, tools, timeout):
        self.requests.append((deepcopy(messages), deepcopy(tools), timeout))
        reply = next(self.replies, None)
        if reply is None:
            pytest.fail("The agent made an unexpected provider request.")
        if isinstance(reply, Exception):
            raise reply
        return deepcopy(reply)

    def calls(self, message):
        return [(call.get("id"), call["function"]["name"], call["function"]["arguments"])
                for call in message.get("tool_calls", [])]

    def feedback(self, call_id, name, content):
        return {"role": "tool", "tool_call_id": call_id, "tool_name": name, "content": content}


def tool_reply(name, arguments, *, call_id="call-1", **metadata):
    return {
        "role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "function": {"name": name, "arguments": arguments}},
        ], **metadata,
    }


def assistant_reply(text, **metadata):
    return {"role": "assistant", "content": text, **metadata}


@pytest.fixture
def frame():
    return pd.DataFrame({"score": [2, 4, 9], "group": ["a", "a", "b"]})


def test_agent_runs_mean_tool_and_supplies_evidence_for_answer(frame):
    provider = FakeProvider(
        tool_reply("column_statistics", {"column": "score"}),
        assistant_reply("ANSWER: The arithmetic mean of score is 5."),
    )

    result = run_agent(frame, "What is the mean score?", provider, timeout=30)

    assert result["status"] == "answered"
    assert result["answer"] == "The arithmetic mean of score is 5."
    assert result["latency_ms"] >= 0
    assert len(result["trace"]) == 1
    trace = result["trace"][0]
    assert trace["tool"] == "column_statistics"
    assert trace["arguments"] == {"column": "score"}
    assert trace["result"]["data"]["mean"] == 5
    assert trace["error"] is None

    first, second = provider.requests
    assert "column_statistics" in {tool["function"]["name"] for tool in first[1]}
    assert 0 < second[2] <= first[2] <= 30
    feedback = next(message for message in second[0] if message["role"] == "tool")
    assert feedback["tool_call_id"] == "call-1"
    assert feedback["tool_name"] == "column_statistics"
    assert json.loads(feedback["content"])["data"]["mean"] == 5


def test_agent_carries_prior_context_and_multiple_current_tool_results(frame):
    history = [
        {"role": "user", "content": "Let's use the score column for comparisons."},
        {"role": "assistant", "content": "I can compare scores by group."},
    ]
    provider = FakeProvider(
        tool_reply("column_statistics", {"column": "score"}),
        tool_reply("query_table", {"aggregation": "mean", "column": "score", "group_by": "group"},
                   call_id="call-2"),
        assistant_reply("The overall mean is 5. Group a averages 3 and group b averages 9."),
    )

    result = run_agent(frame, "How does the overall mean compare to each group's mean?",
                       provider, history=history)

    assert result["status"] == "answered"
    assert [entry["tool"] for entry in result["trace"]] == ["column_statistics", "query_table"]
    assert result["trace"][1]["error"] is None
    initial_messages = provider.requests[0][0]
    assert any("use the score column" in message["content"] for message in initial_messages)
    final_messages = provider.requests[-1][0]
    assert [message["tool_call_id"] for message in final_messages if message["role"] == "tool"] == [
        "call-1", "call-2",
    ]


def test_agent_rejects_an_unknown_tool_without_creating_evidence(frame):
    provider = FakeProvider(
        tool_reply("invented_tool", {}),
        assistant_reply("UNSUPPORTED: The requested operation is unavailable."),
    )

    result = run_agent(frame, "Use the invented tool.", provider)

    assert result["status"] in {"unsupported", "error"}
    assert len(result["trace"]) == 1
    entry = result["trace"][0]
    assert entry["tool"] == "invented_tool"
    assert entry["result"] is None
    assert entry["error"]


@pytest.mark.parametrize(
    "response, status",
    [("UNSUPPORTED: The table has no geographic coordinates.", "unsupported"),
     ("CLARIFICATION: Which column should I compare?", "clarification")],
)
def test_agent_accepts_explicit_non_answer_without_tool_calls(frame, response, status):
    provider = FakeProvider(assistant_reply(response))

    result = run_agent(frame, "Compare this data.", provider)

    assert result["status"] == status
    assert result["trace"] == []


def test_agent_does_not_accept_an_unsupported_numerical_guess(frame):
    guess = assistant_reply("The mean score is 100.")
    provider = FakeProvider(guess, guess, guess)

    result = run_agent(frame, "What is the mean score?", provider, max_rounds=2)

    assert result["status"] in {"unsupported", "error", "limit"}
    assert result["trace"] == []
    assert "100" not in result["answer"]


def test_agent_limits_tool_rounds_and_disables_tools_for_final_answer(frame):
    provider = FakeProvider(
        tool_reply("column_statistics", {"column": "score"}),
        tool_reply("profile_dataset", {}, call_id="call-2"),
        tool_reply("query_table", {"aggregation": "count"}, call_id="call-3"),
    )

    result = run_agent(frame, "Describe the data and the score column.", provider, max_rounds=2)

    assert result["status"] == "limit"
    assert [entry["tool"] for entry in result["trace"]] == ["column_statistics", "profile_dataset"]
    assert len(provider.requests) == 3
    assert provider.requests[-1][1] == []


def test_agent_reports_provider_failure_without_evidence(frame):
    provider = FakeProvider(RuntimeError("provider unavailable"))

    result = run_agent(frame, "What is the mean score?", provider)

    assert result["status"] == "error"
    assert result["answer"]
    assert result["trace"] == []
    assert len(provider.requests) == 1


def test_agent_does_not_return_private_model_thinking(frame):
    provider = FakeProvider(
        tool_reply("column_statistics", {"column": "score"}, thinking="private first response"),
        assistant_reply("The mean is 5.", thinking="private final response"),
    )

    result = run_agent(frame, "What is the mean score?", provider)

    assert result["status"] == "answered"
    serialized = json.dumps(result, allow_nan=False)
    assert "thinking" not in serialized
    assert "private first response" not in serialized
    assert "private final response" not in serialized
