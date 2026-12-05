"""Run a two-turn statistical tool probe against a local Ollama model."""

import argparse
from collections.abc import Callable
import json
import re
from statistics import mean
import sys
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from . import ollama_local


class MeanArguments(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    values: list[FiniteFloat] = Field(min_length=1, max_length=100)


def calculate_mean(arguments: dict) -> dict:
    values = MeanArguments.model_validate(arguments).values
    return {"mean": mean(values), "count": len(values)}


def run_probe(model: str, *, chat: Callable) -> dict:
    values = [4, 8, 15, 16, 23, 42]
    tool = {"type": "function", "function": {
        "name": "calculate_mean", "description": "Compute the arithmetic mean of a list.",
        "parameters": MeanArguments.model_json_schema(),
    }}
    prompt = f"Call the calculate_mean tool with values {values}."
    messages = [{"role": "user", "content": prompt}]
    first = chat(model, messages, [tool])
    calls = first.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise ValueError("Expected exactly one native tool call.")
    function = calls[0].get("function")
    if not isinstance(function, dict) or function.get("name") != "calculate_mean":
        raise ValueError("Unexpected tool name.")
    arguments = function.get("arguments")
    result = calculate_mean(arguments)
    if arguments["values"] != values:
        raise ValueError("The model changed the input numbers.")
    feedback = {"role": "tool", "tool_name": "calculate_mean", "content": json.dumps(result)}
    if calls[0].get("id"):
        feedback["tool_call_id"] = calls[0]["id"]
    final = chat(model, [*messages, first, feedback,
                        {"role": "user", "content": "Reply with only the numerical mean from the tool."}], [])
    answer = final.get("content") or ""
    # Accept a bare number or the short, unambiguous mean statement used by some models.
    match = re.fullmatch(r"(?:the (?:arithmetic )?mean(?: of the six values)? is\s+)?"
                         r"([+-]?\d+(?:\.\d+)?)(?:\.)?", answer.strip(), re.I)
    if final.get("tool_calls") or not match or float(match[1]) != result["mean"]:
        raise ValueError(f"The final answer did not report the computed mean: {answer[:200]!r}")
    return {"model": model, "tool": "calculate_mean", "arguments": arguments,
            "result": result, "answer": answer}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=ollama_local.DEFAULT_MODEL)
    args = parser.parse_args()
    started = perf_counter()
    try:
        ollama_local.verify_model(args.model)
        output = run_probe(args.model, chat=ollama_local.chat)
    except (ValueError, RuntimeError) as exc:
        print(f"Probe failed: {exc}", file=sys.stderr)
        return 1
    output["elapsed_seconds"] = round(perf_counter() - started, 3)
    print(json.dumps(output, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
