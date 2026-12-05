"""Run a bounded analytical conversation using locally executed tools."""

from collections import deque
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation, localcontext
from math import isfinite
import re
from time import monotonic

import pandas as pd

from .dataset import dataset_schema
from .evidence import model_evidence
from .prompts import FINAL_STEP_PROMPT, NEXT_STEP_PROMPT, SYSTEM_PROMPT, current_request, data_json
from .schemas import tool_definitions
from .tools import execute_tool


MAX_ROUNDS = 5
MAX_PROFILE_ROUNDS = 2
MAX_CALLS_PER_ROUND = 3
MAX_TIMEOUT = 600
MAX_QUESTION_CHARS = 2_000
MAX_ANSWER_CHARS = 4_000
MAX_HISTORY_MESSAGES = 6
MAX_HISTORY_MESSAGE_CHARS = 450
MAX_SCHEMA_BYTES = 3_500
MAX_ASSISTANT_BYTES = 8_000
MAX_ARGUMENT_BYTES = 2_000
MAX_EVIDENCE_BYTES = 4_000
MAX_CONTEXT_BYTES = 24_000
_NUMBER = re.compile(r"(?<![\w.])[+\-−]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+|(?=\.[0-9]))"
                     r"(?:\.[0-9]+)?(?:[eE][+\-]?[0-9]+)?%?(?!\w)")
_LIST_NUMBER = re.compile(r"^\s*[0-9]+[.)]\s+", re.MULTILINE)


def _byte_count(value: str) -> int:
    return len(value.encode("utf-8", errors="surrogatepass"))


def _elapsed_ms(started: float) -> int:
    return round((monotonic() - started) * 1_000)


def _history_messages(history: Sequence) -> list[dict]:
    messages = deque(maxlen=MAX_HISTORY_MESSAGES)
    for entry in history[-MAX_HISTORY_MESSAGES:]:
        if not isinstance(entry, dict):
            continue
        role, content = entry.get("role"), entry.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            messages.append({"role": role, "content": content[:MAX_HISTORY_MESSAGE_CHARS]})
        elif isinstance(entry.get("question"), str) and isinstance(entry.get("answer"), str):
            messages.append({"role": "user", "content": entry["question"][:MAX_HISTORY_MESSAGE_CHARS]})
            messages.append({"role": "assistant", "content": entry["answer"][:MAX_HISTORY_MESSAGE_CHARS]})
    return list(messages)


def _schema_preview(frame: pd.DataFrame, question: str) -> list[dict]:
    schema = dataset_schema(frame)
    mentioned = [column for column in schema if re.search(
        rf"(?<!\w){re.escape(column['name'])}(?!\w)", question, flags=re.IGNORECASE
    )]
    mentioned_names = {column["name"] for column in mentioned}
    ordered = mentioned + [column for column in schema if column["name"] not in mentioned_names]
    selected = []
    size = 2
    for entry in ordered:
        size += 1 + _byte_count(data_json(entry))
        if size > MAX_SCHEMA_BYTES:
            break
        selected.append(entry)
    return selected


def _is_profile(profile, frame: pd.DataFrame) -> bool:
    return (
        isinstance(profile, dict)
        and profile.get("operation") == "profile_dataset"
        and isinstance(profile.get("data"), dict)
        and profile["data"].get("rows") == len(frame)
        and profile["data"].get("columns") == len(frame.columns)
        and isinstance(profile.get("warnings"), list)
    )


def _feedback(result: dict, *, cloud: bool, row_count: int) -> tuple[dict | None, str]:
    evidence = model_evidence(result, cloud=cloud, row_count=row_count)
    serialized = data_json(evidence)
    if _byte_count(serialized) > MAX_EVIDENCE_BYTES:
        return None, data_json({"error": "The result is too large to provide as evidence. Request a smaller result."})
    return evidence, serialized


def _reported_numbers(text: str):
    for match in _NUMBER.finditer(text):
        token = match[0].replace(",", "").replace("−", "-")
        if len(token) > 40:
            raise InvalidOperation
        value = Decimal(token.removesuffix("%"))
        if not -324 <= value.adjusted() <= 308 or not -360 <= value.as_tuple().exponent <= 308:
            raise InvalidOperation
        yield value, token.endswith("%")


def _numbers_supported(answer: str, question: str, evidence: list[dict]) -> bool:
    """Check that reported numerals can be traced to current evidence or question labels."""
    try:
        claims = list(_reported_numbers(_LIST_NUMBER.sub("", answer)))
        if not claims:
            return True
        references = set(_reported_numbers(question))
        computed = {value for value, _ in _reported_numbers(data_json(evidence))}
        if any(result.get("operation") == "detect_outliers" and result.get("data", {}).get("method") == "iqr"
               for result in evidence):
            computed.add(Decimal("1.5"))
        with localcontext() as context:
            context.prec = 720
            for value, percent in claims:
                if (value, percent) in references or value in computed:
                    continue
                unit = Decimal(1).scaleb(value.as_tuple().exponent)
                if any(
                    candidate.quantize(unit) == value
                    for source in computed
                    for candidate in ((source, source * 100) if percent else (source,))
                ):
                    continue
                return False
    except InvalidOperation:
        return False
    return True


def _final_message(content, question: str, evidence: list[dict]) -> tuple[str, str]:
    if not isinstance(content, str) or not content.strip():
        return "error", "The model returned no answer."
    content = content.strip()
    if len(content) > MAX_ANSWER_CHARS:
        return "limit", "The model answer exceeded the response limit."
    if any(tag in content.lower() for tag in ("<|channel>", "<channel|>", "<think>", "</think>", "<|tool_call>")):
        return "error", "The model returned internal markers instead of a final answer."
    prefix, separator, remainder = content.partition(":")
    if separator:
        marker = prefix.strip().upper()
        if marker in {"ANSWER", "CLARIFICATION", "UNSUPPORTED"} and not remainder.strip():
            return "error", "The model returned an empty response after its status marker."
        if marker == "CLARIFICATION":
            return "clarification", remainder.strip()
        if marker == "UNSUPPORTED":
            return "unsupported", remainder.strip()
        if marker == "ANSWER":
            content = remainder.strip()
    if evidence:
        if not _numbers_supported(content, question, evidence):
            return "error", "The model reported a number that the current tool evidence did not support."
        return "answered", content
    return "error", "The model did not obtain tool evidence for this question."


def run_agent(frame: pd.DataFrame, question: str, provider, *, history=(), initial_profile=None,
              max_rounds: int = MAX_ROUNDS, timeout: float = MAX_TIMEOUT,
              aggregate_only: bool = False) -> dict:
    """Answer from current local evidence with at most five tool-bearing rounds."""
    started = monotonic()
    trace = []

    def finish(status: str, answer: str) -> dict:
        return {"answer": answer, "status": status, "trace": trace, "latency_ms": _elapsed_ms(started)}

    if not isinstance(question, str) or not question.strip():
        return finish("clarification", "What would you like to learn from the table?")
    question = question.strip()
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or any(
        not isinstance(name, str) for name in frame.columns
    ):
        return finish("error", "Analysis requires a table with unique text column names.")
    if len(question) > MAX_QUESTION_CHARS:
        return finish("limit", f"Keep the question within {MAX_QUESTION_CHARS:,} characters.")
    if type(max_rounds) is not int or max_rounds < 0:
        return finish("error", "The tool round limit must be a nonnegative integer.")
    if type(timeout) not in (int, float) or timeout <= 0 or (type(timeout) is float and not isfinite(timeout)):
        return finish("error", "The time limit must be a positive, finite number of seconds.")

    deadline = started + min(timeout, MAX_TIMEOUT)
    rounds = min(max_rounds, MAX_ROUNDS)
    cloud = provider.is_cloud
    restrict_evidence = cloud or aggregate_only
    evidence = None
    if initial_profile is not None:
        if not _is_profile(initial_profile, frame):
            return finish("error", "The initial profile must describe the current dataset.")
        rounds = min(rounds, MAX_PROFILE_ROUNDS)
        try:
            evidence, _ = _feedback(initial_profile, cloud=restrict_evidence, row_count=len(frame))
        except (TypeError, ValueError):
            return finish("error", "The initial profile could not be encoded as tool evidence.")
        trace.append({"tool": "profile_dataset", "arguments": {}, "result": initial_profile,
                      "error": None, "latency_ms": 0})
    current_results = [evidence] if evidence is not None else []
    eligible_history = history if isinstance(history, Sequence) else []
    if cloud:
        eligible_history = [turn for turn in eligible_history if isinstance(turn, dict)
                            and turn.get("already_shared_with_cloud") is True]
    prior = _history_messages(eligible_history)
    schema = _schema_preview(frame, question)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": current_request(question, schema, len(frame.columns), prior, evidence)},
    ]
    tools = tool_definitions()
    attempted = set()

    for round_number in range(rounds + 1):
        remaining = deadline - monotonic()
        if remaining <= 0:
            return finish("limit", "The analysis ran out of time.")
        allowed_tools = tools if round_number < rounds else []
        sent = messages if allowed_tools else [*messages, {"role": "user", "content": FINAL_STEP_PROMPT}]
        if _byte_count(data_json({"messages": sent, "tools": allowed_tools})) > MAX_CONTEXT_BYTES:
            return finish("limit", "The analysis exceeded the conversation size limit.")

        try:
            assistant = provider.chat(sent, allowed_tools, timeout=remaining)
            if not isinstance(assistant, dict) or assistant.get("role") != "assistant":
                return finish("error", "The model returned an invalid assistant message.")
            if _byte_count(data_json(assistant)) > MAX_ASSISTANT_BYTES:
                return finish("limit", "The model reply exceeded the message size limit.")
            calls = provider.calls(assistant)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            if isinstance(exc, TimeoutError) or monotonic() >= deadline:
                return finish("limit", "The analysis ran out of time.")
            detail = str(exc)[:240] if not cloud else "Check provider settings and connectivity."
            return finish("error", f"The model request failed. {detail}".strip())

        if monotonic() >= deadline:
            return finish("limit", "The analysis ran out of time.")
        if not isinstance(calls, list) or any(
            not isinstance(call, tuple) or len(call) != 3 or not isinstance(call[1], str) for call in calls
        ):
            return finish("error", "The model returned invalid tool-call metadata.")
        if not calls:
            status, answer = _final_message(assistant.get("content"), question, current_results)
            return finish(status, answer)
        if (not allowed_tools or len(calls) > MAX_CALLS_PER_ROUND
                or (initial_profile is not None and len(trace) - 1 + len(calls) > 2)):
            return finish("limit", "The analysis reached the tool-call limit.")

        messages = [*messages, assistant]
        for call_id, name, arguments in calls:
            if monotonic() >= deadline:
                return finish("limit", "The analysis ran out of time.")
            tool_started = monotonic()
            result = None
            problem = None
            bounded_arguments = None
            try:
                if not isinstance(arguments, dict) or _byte_count(data_json(arguments)) > MAX_ARGUMENT_BYTES:
                    raise ValueError("Tool arguments must be a small JSON object.")
                bounded_arguments = arguments
                signature = (name, data_json(arguments, sort_keys=True))
                if signature in attempted:
                    raise ValueError("This exact tool call was already attempted. Use its result or correct the arguments.")
                attempted.add(signature)
                result = execute_tool(frame, name, arguments)
                current_evidence, feedback = _feedback(result, cloud=restrict_evidence, row_count=len(frame))
                if current_evidence is not None:
                    current_results.append(current_evidence)
            except (ArithmeticError, TypeError, ValueError) as exc:
                problem = str(exc)[:300]
                detail = problem if not cloud else "The analytical tool could not use those arguments. Check the schema."
                feedback = data_json({"error": detail})

            trace.append({"tool": name, "arguments": bounded_arguments, "result": result,
                          "error": problem, "latency_ms": _elapsed_ms(tool_started)})
            messages.append(provider.feedback(call_id, name, feedback))

        if round_number + 1 < rounds:
            messages.append({"role": "user", "content": NEXT_STEP_PROMPT})

    return finish("limit", "The analysis reached the tool-call limit.")
