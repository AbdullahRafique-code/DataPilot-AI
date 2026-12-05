"""Native Ollama HTTP. All requests use the numeric loopback address."""

import http.client
import json
from time import monotonic


DEFAULT_MODEL = "gemma4:e4b"
LOCAL_TIMEOUT = 600  # Cold loading the 9.6 GB E4B tag can take several minutes.


def request_json(path: str, payload: dict | None = None, *, timeout: float = LOCAL_TIMEOUT) -> dict:
    # HTTPConnection connects directly, ignores HTTP proxies and never follows redirects.
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
    try:
        body = json.dumps(payload, allow_nan=False).encode() if payload is not None else None
        connection.request("POST" if body is not None else "GET", path, body,
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        raw = response.read(2_000_001)
        if len(raw) > 2_000_000:
            raise RuntimeError("Ollama response exceeded the size limit.")
        if response.status != 200:
            raise RuntimeError(f"Ollama HTTP {response.status}: {raw[:400].decode(errors='replace')}")
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get("error"):
            raise RuntimeError("Ollama returned an invalid response or an inference error.")
        return data
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise RuntimeError(f"Local Ollama request failed at 127.0.0.1:11434: {exc}") from exc
    finally:
        connection.close()


def verify_model(model: str, *, timeout: float = LOCAL_TIMEOUT) -> None:
    deadline = monotonic() + timeout
    installed = {entry["name"] for entry in request_json("/api/tags", timeout=timeout).get("models", [])}
    if model not in installed:
        raise RuntimeError(f"Model {model!r} is missing. Installed tags: {', '.join(sorted(installed))}")
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise RuntimeError("Timed out verifying the local model.")
    details = request_json("/api/show", {"model": model}, timeout=remaining)
    if details.get("remote_model") or details.get("remote_host") or "cloud" in model.lower():
        raise RuntimeError("Local mode requires a model with local weights.")
    if "tools" not in details.get("capabilities", []):
        raise RuntimeError(f"{model} does not advertise native tool calling.")


def chat(model: str, messages: list[dict], tools: list[dict], *,
         timeout: float = LOCAL_TIMEOUT, max_tokens: int = 256) -> dict:
    payload = {"model": model, "messages": messages, "tools": tools, "stream": False,
               "think": False, "keep_alive": "15m", "options": {"temperature": 0, "num_ctx": 4096,
                                          "num_predict": max_tokens}}
    reply = request_json("/api/chat", payload, timeout=timeout)
    if reply.get("done") is not True or reply.get("done_reason") == "length":
        raise RuntimeError("Ollama stopped before producing a complete reply.")
    message = reply.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise RuntimeError("Ollama returned a malformed assistant message.")
    return message
