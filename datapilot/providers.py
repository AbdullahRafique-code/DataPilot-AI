"""Provider interface and native message handling for local Ollama."""

from math import isfinite
from time import monotonic
from typing import Protocol

from . import ollama_local


ToolCall = tuple[str | None, str, dict]


class Provider(Protocol):
    model: str
    is_cloud: bool

    def chat(self, messages: list[dict], tools: list[dict], timeout: float) -> dict: ...

    def calls(self, message: dict) -> list[ToolCall]: ...

    def feedback(self, call_id: str | None, name: str, content: str) -> dict: ...


class OllamaProvider:
    is_cloud = False

    def __init__(self, model: str = ollama_local.DEFAULT_MODEL):
        self.model = model

    def chat(self, messages: list[dict], tools: list[dict], timeout: float) -> dict:
        if not isfinite(timeout) or timeout <= 0:
            raise ValueError("The Ollama request timeout must be finite and positive.")
        started = monotonic()
        model = self.model
        # A tag can be replaced between turns, so check it before each request.
        ollama_local.verify_model(model, timeout=timeout)
        remaining = timeout - (monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("The Ollama request timed out while validating the local model.")
        return ollama_local.chat(model, messages, tools, timeout=remaining, max_tokens=400)

    def calls(self, message: dict) -> list[ToolCall]:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ValueError("Ollama tool calls must belong to an assistant message.")
        native_calls = message.get("tool_calls", [])
        if not isinstance(native_calls, list):
            raise ValueError("Ollama tool calls must be a list.")

        calls: list[ToolCall] = []
        seen_ids: set[str] = set()
        for position, call in enumerate(native_calls, start=1):
            if not isinstance(call, dict) or call.get("type", "function") != "function":
                raise ValueError(f"Ollama tool call {position} must be a function call object.")
            function = call.get("function")
            if not isinstance(function, dict):
                raise ValueError(f"Ollama tool call {position} is missing its function object.")
            name = function.get("name")
            arguments = function.get("arguments")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"Ollama tool call {position} is missing its function name.")
            if not isinstance(arguments, dict) or any(not isinstance(key, str) for key in arguments):
                raise ValueError(f"Ollama tool call {position} must provide arguments as an object.")

            call_id = call.get("id")
            if call_id is not None:
                if not isinstance(call_id, str) or not call_id.strip() or call_id in seen_ids:
                    raise ValueError(f"Ollama tool call {position} has an invalid or duplicate ID.")
                seen_ids.add(call_id)
            calls.append((call_id, name, arguments))
        return calls

    def feedback(self, call_id: str | None, name: str, content: str) -> dict:
        message = {"role": "tool", "tool_name": name, "content": content}
        if call_id is not None:
            message["tool_call_id"] = call_id
        return message
