"""Consent-gated access to DeepSeek's official Chat Completions endpoint."""

import json
from math import isfinite
import os
import re
from time import monotonic

import httpx
from openai import APIError, APIStatusError, APITimeoutError, OpenAI

from .providers import ToolCall


DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
_CHAT_URL = httpx.URL(f"{DEEPSEEK_BASE_URL}/chat/completions")
_MODELS = {DEFAULT_DEEPSEEK_MODEL, "deepseek-v4-pro"}
_FLASH_ALIASES = {"deepseek-v4-flash", "deepseek-v4-flash-vision-exp"}
_MAX_TIMEOUT = 90
_MAX_REQUEST_BYTES = 32_000
_MAX_RESPONSE_BYTES = 65_536
_MAX_CONTENT_BYTES = 8_000
_MAX_ARGUMENT_BYTES = 4_000
_MAX_TOOL_CALLS = 8
_MAX_TOKENS = 500
_CALL_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_FUNCTION_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


class _TransportRejection(RuntimeError):
    """A transport rejection whose text is safe to show to the caller."""


def _http_error(status: int) -> _TransportRejection:
    if status == 401:
        return _TransportRejection("DeepSeek did not accept the API key.")
    if status == 429:
        return _TransportRejection("DeepSeek is rate limiting requests.")
    return _TransportRejection(f"DeepSeek request failed with HTTP {status}.")


def _check_request(request: httpx.Request) -> None:
    if request.method != "POST" or request.url != _CHAT_URL:
        raise _TransportRejection("DeepSeek requests must use the official HTTPS chat endpoint.")
    if len(request.content) > _MAX_REQUEST_BYTES:
        raise _TransportRejection("DeepSeek request exceeded the size limit.")
    request.headers.pop("OpenAI-Organization", None)
    request.headers.pop("OpenAI-Project", None)


def _check_response(response: httpx.Response) -> None:
    # The SDK otherwise consumes an error body before exposing it to the caller.
    try:
        if response.status_code != 200:
            raise _http_error(response.status_code)
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise _TransportRejection("DeepSeek returned an unexpected response encoding.")
        length = int(response.headers.get("Content-Length", "0"))
        if length < 0:
            raise _TransportRejection("DeepSeek returned an invalid response size.")
        if length > _MAX_RESPONSE_BYTES:
            raise _TransportRejection("DeepSeek response exceeded the size limit.")
    except _TransportRejection:
        response.close()
        raise
    except ValueError:
        response.close()
        raise _TransportRejection("DeepSeek returned an invalid response size.") from None


def _http_client(timeout: float) -> httpx.Client:
    return httpx.Client(
        timeout=httpx.Timeout(timeout, connect=min(timeout, 10)),
        trust_env=False,
        follow_redirects=False,
        headers={"Accept-Encoding": "identity"},
        event_hooks={"request": [_check_request], "response": [_check_response]},
    )


def _valid_id(call_id) -> bool:
    return isinstance(call_id, str) and _CALL_ID.fullmatch(call_id) is not None


def _valid_name(name) -> bool:
    return isinstance(name, str) and _FUNCTION_NAME.fullmatch(name) is not None


def _arguments(value) -> dict:
    if not isinstance(value, str) or len(value.encode("utf-8")) > _MAX_ARGUMENT_BYTES:
        raise ValueError("DeepSeek function arguments must be a bounded JSON string.")
    try:
        arguments = json.loads(value)
        json.dumps(arguments, allow_nan=False)
    except (ValueError, RecursionError):
        raise ValueError("DeepSeek function arguments must contain valid JSON.") from None
    if not isinstance(arguments, dict):
        raise ValueError("DeepSeek function arguments must contain a JSON object.")
    return arguments


def _native_calls(message: dict) -> tuple[list[dict], list[ToolCall]]:
    source = message.get("tool_calls")
    if source is None:
        return [], []
    if not isinstance(source, list) or len(source) > _MAX_TOOL_CALLS:
        raise ValueError("DeepSeek tool-call metadata is invalid or exceeds the call limit.")
    calls = []
    native = []
    seen = set()
    for entry in source:
        if not isinstance(entry, dict) or entry.get("type") != "function":
            raise ValueError("DeepSeek tool calls must declare a function.")
        call_id = entry.get("id")
        if not _valid_id(call_id) or call_id in seen:
            raise ValueError("DeepSeek tool calls require distinct IDs.")
        function = entry.get("function")
        if not isinstance(function, dict) or not _valid_name(function.get("name")):
            raise ValueError("DeepSeek tool calls require a valid function name.")
        name = function["name"]
        raw_args = function.get("arguments")
        calls.append((call_id, name, _arguments(raw_args)))
        native.append({"type": "function", "id": call_id, "function": {"name": name, "arguments": raw_args}})
        seen.add(call_id)
    return native, calls


def _assistant_message(message: dict) -> dict:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ValueError("DeepSeek returned invalid assistant message metadata.")
    content = message.get("content")
    if content is not None and (not isinstance(content, str) or len(content.encode("utf-8")) > _MAX_CONTENT_BYTES):
        raise ValueError("DeepSeek assistant content is invalid or exceeds the size limit.")
    if content and any(tag in content.lower() for tag in ("<think>", "</think>", "<|channel>")):
        raise ValueError("DeepSeek returned internal markers in assistant content.")
    native, _ = _native_calls(message)
    result = {"role": "assistant", "content": content}
    if native:
        result["tool_calls"] = native
    return result


def _wire_messages(messages: list[dict]) -> list[dict]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("DeepSeek requires a conversation to analyze.")
    prepared = []
    pending = set()
    seen = set()
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("DeepSeek conversation messages must be objects.")
        role = message.get("role")
        content = message.get("content")
        if role == "tool":
            call_id = message.get("tool_call_id")
            if not _valid_id(call_id) or call_id not in pending or not isinstance(content, str):
                raise ValueError("DeepSeek tool feedback requires a matching pending call ID and text content.")
            pending.remove(call_id)
            prepared.append({"role": "tool", "tool_call_id": call_id, "content": content})
            continue
        if pending:
            raise ValueError("DeepSeek requires every tool result immediately after its assistant call.")
        if role == "assistant":
            assistant = _assistant_message(message)
            pending = {call["id"] for call in assistant.get("tool_calls", [])}
            if pending & seen:
                raise ValueError("DeepSeek tool call IDs cannot be reused in the same request.")
            seen.update(pending)
            prepared.append(assistant)
        elif role in ("system", "user") and isinstance(content, str):
            prepared.append({"role": role, "content": content})
        else:
            raise ValueError("DeepSeek conversation contains an invalid message role or content.")
    if pending:
        raise ValueError("DeepSeek conversation is missing tool feedback.")
    return prepared


def _reply(body: bytearray, api_key: str) -> dict:
    if api_key.encode("utf-8") in body:
        raise ValueError("DeepSeek returned credentials in the response body.")
    payload = json.loads(body)
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("DeepSeek response must have one completion choice.")
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    if finish_reason == "length":
        raise RuntimeError("DeepSeek reached its output token limit before completing the reply.")
    if finish_reason not in ("stop", "tool_calls"):
        raise RuntimeError("DeepSeek did not produce a complete reply.")
    assistant = _assistant_message(choice.get("message"))
    if (finish_reason == "tool_calls") != bool(assistant.get("tool_calls")):
        raise ValueError("DeepSeek completion and tool-call metadata do not match.")
    if json.dumps(api_key)[1:-1] in json.dumps(assistant):
        raise ValueError("DeepSeek returned credentials in the assistant message.")
    return assistant


class DeepSeekProvider:
    """Run consented requests against one fixed HTTPS origin."""

    is_cloud = True

    def __init__(self, model: str | None = None, *, consent: bool = False):
        if consent is not True:
            raise PermissionError("DeepSeek requires explicit consent for cloud analysis.")
        self._consent = consent
        selected = model if model is not None else os.getenv("DEEPSEEK_MODEL") or DEFAULT_DEEPSEEK_MODEL
        selected = selected.strip() if isinstance(selected, str) else None
        if selected in _FLASH_ALIASES:
            selected = DEFAULT_DEEPSEEK_MODEL
        if selected not in _MODELS:
            raise ValueError("Use deepseek-flash or deepseek-v4-pro as the DeepSeek model.")
        self.model = selected

    def chat(self, messages: list[dict], tools: list[dict], timeout: float) -> dict:
        if self._consent is not True:
            raise PermissionError("DeepSeek requires explicit consent for cloud analysis.")
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("Set DEEPSEEK_API_KEY to use DeepSeek.")
        if len(api_key) > 256 or not api_key.isascii() or any(not character.isprintable() for character in api_key):
            raise RuntimeError("DEEPSEEK_API_KEY must be a valid API key.")
        if type(timeout) not in (int, float) or timeout <= 0 or (type(timeout) is float and not isfinite(timeout)):
            raise ValueError("The DeepSeek request timeout must be finite and positive.")
        timeout = min(timeout, _MAX_TIMEOUT)
        deadline = monotonic() + timeout
        if not isinstance(tools, list) or any(
            not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(tool.get("function"), dict)
            for tool in tools
        ):
            raise ValueError("DeepSeek accepts only client-executed function tools.")
        payload = {"model": self.model, "messages": _wire_messages(messages), "stream": False,
                   "temperature": 0, "max_tokens": _MAX_TOKENS}
        if tools:
            payload.update(tools=tools, tool_choice="auto")
        thinking = {"thinking": {"type": "disabled"}}
        serialized = json.dumps({**payload, **thinking}, allow_nan=False, separators=(",", ":"))
        if len(serialized.encode("utf-8")) > _MAX_REQUEST_BYTES:
            raise ValueError("DeepSeek request exceeded the size limit.")
        if json.dumps(api_key)[1:-1] in serialized:
            raise ValueError("DeepSeek request messages must not contain the API key.")

        try:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("The DeepSeek request timed out.")
            with _http_client(remaining) as http_client:
                with OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL, http_client=http_client,
                            organization="", project="", timeout=http_client.timeout, max_retries=0) as client:
                    with client.chat.completions.with_streaming_response.create(**payload, extra_body=thinking) as response:
                        body = bytearray()
                        for chunk in response.iter_bytes():
                            if monotonic() >= deadline:
                                raise TimeoutError("The DeepSeek request timed out.")
                            if len(body) + len(chunk) > _MAX_RESPONSE_BYTES:
                                raise RuntimeError("DeepSeek response exceeded the size limit.")
                            body.extend(chunk)
            if monotonic() >= deadline:
                raise TimeoutError("The DeepSeek request timed out.")
            return _reply(body, api_key)
        except (APITimeoutError, httpx.TimeoutException):
            raise TimeoutError("The DeepSeek request timed out.") from None
        except APIStatusError as exc:
            raise _http_error(exc.status_code) from None
        except (APIError, httpx.HTTPError, TypeError, ValueError, RecursionError) as exc:
            if isinstance(exc.__cause__, _TransportRejection):
                raise exc.__cause__ from None
            raise RuntimeError("DeepSeek request failed or returned an invalid response.") from None

    def calls(self, message: dict) -> list[ToolCall]:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise ValueError("DeepSeek tool calls must belong to an assistant message.")
        return _native_calls(message)[1]

    def feedback(self, call_id: str | None, name: str, content: str) -> dict:
        if not _valid_id(call_id) or not isinstance(content, str):
            raise ValueError("DeepSeek tool feedback requires a valid call ID and text content.")
        return {"role": "tool", "tool_call_id": call_id, "content": content}
