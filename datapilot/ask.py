"""Run one conversational analysis locally without starting the web interface."""

import argparse
import json
from pathlib import Path
import sys

from .agent import run_agent
from .dataset import MAX_UPLOAD_BYTES, load_dataset
from .ollama_local import DEFAULT_MODEL
from .providers import OllamaProvider


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("question")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--separator", default=",")
    args = parser.parse_args()
    try:
        if args.dataset.stat().st_size > MAX_UPLOAD_BYTES:
            raise ValueError("The file exceeds the upload size limit.")
        frame = load_dataset(args.dataset.read_bytes(), args.dataset.name, args.separator)
        run = run_agent(frame, args.question, OllamaProvider(args.model))
        print(json.dumps(run, indent=2, allow_nan=False))
        return 0 if run["status"] in {"answered", "unsupported", "clarification"} else 1
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Analysis failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
