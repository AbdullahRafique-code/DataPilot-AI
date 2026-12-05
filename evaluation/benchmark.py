"""Prepare, run, and summarize the public-dataset benchmark."""

import argparse
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
import json
from os import fsync
from os.path import relpath
from pathlib import Path
import platform
from statistics import fmean, median
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

from datapilot.agent import MAX_CALLS_PER_ROUND, MAX_ROUNDS, MAX_TIMEOUT, run_agent
from datapilot.deepseek import DeepSeekProvider
from datapilot.ollama_local import DEFAULT_MODEL, request_json, verify_model
from datapilot.providers import OllamaProvider

from .cases import CASES, reference
from .datasets import DATASETS, DEFAULT_DATA_DIR, load_public
from .scoring import score


FORMAT_VERSION = 1
LOCAL_WARM_TIMEOUT = 1_200
ROOT = Path(__file__).resolve().parents[1]
SOURCE_MODULES = (
    "evaluation/benchmark.py", "evaluation/cases.py", "evaluation/datasets.py", "evaluation/scoring.py",
    "datapilot/agent.py", "datapilot/prompts.py", "datapilot/evidence.py", "datapilot/schemas.py",
    "datapilot/tools.py", "datapilot/analysis.py", "datapilot/dataset.py", "datapilot/charts.py",
    "datapilot/providers.py", "datapilot/ollama_local.py", "datapilot/deepseek.py",
)
AUTOMATED_METRICS = (
    "tool_selection_correct", "tool_arguments_correct", "tool_result_correct", "final_numeric_correct",
    "numerical_correct", "status_correct", "task_completed", "invalid_or_ambiguous_correct",
)
REVIEWABLE_STATUSES = {"answered", "unsupported", "clarification"}


def _timestamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


def _digest(value):
    encoded = json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(encoded).hexdigest()


def _file_digest(path):
    with path.open("rb") as source:
        return sha256(source.read()).hexdigest()


def _code_info():
    return {"python": platform.python_version(),
            "packages": {name: version(name) for name in ("pandas", "numpy", "openpyxl", "pydantic", "openai")},
            "source_sha256": {name: _file_digest(ROOT / name) for name in SOURCE_MODULES}}


def _read_json(path, artifact):
    raw = path.read_bytes()
    data = json.loads(raw)
    if (not isinstance(data, dict) or data.get("artifact") != artifact
            or data.get("format_version") != FORMAT_VERSION):
        raise ValueError(f"{path.name} is not a supported {artifact} artifact.")
    return data, sha256(raw).hexdigest()


def _dump(stream, data):
    json.dump(data, stream, indent=2, allow_nan=False)
    stream.write("\n")


def _write_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        _dump(stream, data)


def _checkpoint(path, data):
    temp_path = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
                                delete=False) as stream:
            temp_path = Path(stream.name)
            _dump(stream, data)
            stream.flush()
            fsync(stream.fileno())
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _dataset_info(name):
    source = DATASETS[name]
    return {"name": name, "filename": source.filename, "sha256": source.sha256,
            "archive_sha256": source.archive_sha256, "source_url": source.url,
            "separator": source.separator, "loader_sha256": _file_digest(ROOT / "evaluation/datasets.py")}


def _freeze(cases, data_dir):
    frames = {}
    sources = {}
    items = []
    for case in cases:
        name = case["dataset"]
        if name not in frames:
            frames[name] = load_public(name, data_dir)
            sources[name] = _dataset_info(name)
        content = {"case": case, "dataset": sources[name], "reference": reference(case, frames[name])}
        items.append({**content, "digest": _digest(content)})
    return items, frames


def _prepare(args):
    if args.out.exists():
        raise FileExistsError(f"Choose an unused review path. {args.out} already exists.")
    items, _ = _freeze(CASES, args.data_dir)
    try:
        data_location = relpath(args.data_dir.resolve(), args.out.parent.resolve())
    except ValueError:  # Windows paths can live on different drives.
        data_location = str(args.data_dir.resolve())
    manifest = {
        "artifact": "benchmark_review", "format_version": FORMAT_VERSION, "prepared_at": _timestamp(),
        "data_dir": Path(data_location).as_posix(), "code": _code_info(),
        "review_instructions": ("Check the question and independent reference against the source dataset. "
                                "If both are correct, enter your name in reviewed_by and copy digest into reviewed_digest."),
        "items": [{**item, "reviewed_by": "", "reviewed_digest": ""} for item in items],
    }
    _write_new(args.out, manifest)
    print(f"Prepared {len(items)} questions for human review in {args.out}.")
    return 0


def _review_index(review):
    if not isinstance(review.get("items"), list):
        raise ValueError("The benchmark review must contain an items list.")
    index = {}
    for item in review["items"]:
        case = item.get("case") if isinstance(item, dict) else None
        case_id = case.get("id") if isinstance(case, dict) else None
        if not isinstance(case_id, str) or not case_id or case_id in index:
            raise ValueError("Review items must have distinct nonempty question IDs.")
        index[case_id] = item
    return index


def _check_reviews(items, review, development):
    index = _review_index(review)
    missing_reviews = []
    for item in items:
        case_id = item["case"]["id"]
        reviewed = index.get(case_id, {})
        content = {key: reviewed.get(key) for key in ("case", "dataset", "reference")}
        if reviewed.get("digest") != item["digest"] or _digest(content) != item["digest"]:
            raise ValueError(f"Review artifact is missing or stale for {case_id}.")
        reviewer = reviewed.get("reviewed_by")
        if (isinstance(reviewer, str) and reviewer.strip() and reviewed.get("reviewed_digest") == item["digest"]):
            item["reviewed_by"] = reviewer.strip()
        else:
            item["reviewed_by"] = None
            missing_reviews.append(case_id)
    if missing_reviews and not development:
        raise ValueError(f"Human review bound to the current digest is required for {', '.join(missing_reviews)}.")


def _ollama_digest(model):
    try:
        tags = request_json("/api/tags", timeout=5).get("models", [])
    except (OSError, RuntimeError, ValueError):
        return None
    if not isinstance(tags, list):
        return None
    for entry in tags:
        if isinstance(entry, dict) and (entry.get("name") == model or entry.get("model") == model):
            digest = entry.get("digest")
            if isinstance(digest, str):
                return digest
    return None


def _settings(provider):
    settings = {
        "aggregate_only": True, "history": False, "max_tool_rounds": MAX_ROUNDS,
        "max_calls_per_round": MAX_CALLS_PER_ROUND,
        "question_timeout_seconds": MAX_TIMEOUT, "temperature": 0, "thinking": False,
    }
    if provider == "ollama":
        settings.update(max_output_tokens=400, context_tokens=4096, keep_alive="15m")
    else:
        settings.update(max_output_tokens=500, request_timeout_cap_seconds=90, retries=0)
    return settings


def _safe_error(exc, cloud):
    return type(exc).__name__ if cloud else f"{type(exc).__name__} {str(exc)[:300]}".strip()


def _warm_local(model, settings, result):
    started = perf_counter()
    try:
        verify_model(model, timeout=LOCAL_WARM_TIMEOUT)
        remaining = LOCAL_WARM_TIMEOUT - (perf_counter() - started)
        if remaining <= 0:
            raise TimeoutError("Ollama warm-up exceeded its time limit.")
        reply = request_json("/api/chat", {
            "model": model, "messages": [], "stream": False, "keep_alive": settings["keep_alive"],
            "options": {"num_ctx": settings["context_tokens"]},
        }, timeout=remaining)
        if perf_counter() - started >= LOCAL_WARM_TIMEOUT:
            raise TimeoutError("Ollama warm-up exceeded its time limit.")
        if reply.get("done") is not True:
            raise RuntimeError("Ollama did not confirm that the model loaded.")
    except KeyboardInterrupt:
        result.update(status="interrupted", error="Ollama warm-up was interrupted.")
        raise
    except Exception as exc:
        result.update(status="failed", error=_safe_error(exc, cloud=False))
        raise RuntimeError(f"Ollama warm-up failed. {result['error']}") from exc
    else:
        result["status"] = "completed"
    finally:
        result["elapsed_ms"] = round((perf_counter() - started) * 1_000)


def _evaluate(item, frame, provider):
    started = perf_counter()
    started_at = _timestamp()
    case = item["case"]
    try:
        response = run_agent(frame, case["question"], provider, history=(), aggregate_only=True,
                             max_rounds=MAX_ROUNDS, timeout=MAX_TIMEOUT)
        error = response["answer"] if response["status"] in {"error", "limit"} else None
        json.dumps(response, allow_nan=False)
    except Exception as exc:
        error = _safe_error(exc, provider.is_cloud)
        response = {"answer": "", "status": "error", "trace": [], "latency_ms": round((perf_counter() - started) * 1_000)}
    try:
        scores = score(case, item["reference"], response)
        json.dumps(scores, allow_nan=False)
    except Exception as exc:
        scores = None
        scoring_error = f"Scoring failed ({_safe_error(exc, provider.is_cloud)})."
        error = f"{error} {scoring_error}" if error else scoring_error
    return {
        "id": case["id"], "case": case, "case_digest": item["digest"], "dataset": item["dataset"],
        "reference": item["reference"], "reviewed_by": item["reviewed_by"], "started_at": started_at,
        "finished_at": _timestamp(), **response, "error": error, "scores": scores,
    }


def _run(args):
    cloud = args.provider == "deepseek"
    if args.development and args.split != "dev":
        raise ValueError("Development mode is available for the dev split only.")
    if cloud and args.warm_local:
        raise ValueError("--warm-local is available for Ollama runs only.")
    if cloud and not args.allow_cloud:
        raise ValueError("DeepSeek requires --allow-cloud to send questions, column names, and aggregates off this computer.")
    if args.output.exists():
        raise FileExistsError(f"Choose an unused output path. {args.output} already exists.")

    review, review_hash = _read_json(args.review, "benchmark_review")
    location = review.get("data_dir")
    if not isinstance(location, str) or not location:
        raise ValueError("The review artifact must identify its data directory.")
    cases = [case for case in CASES if case["split"] == args.split]
    if not cases:
        raise ValueError(f"No cases are defined for {args.split}.")
    items, frames = _freeze(cases, args.review.parent / location)
    _check_reviews(items, review, args.development)
    model_tag = args.model if cloud else args.model or DEFAULT_MODEL
    warmup = None if cloud else {
        "status": "pending" if args.warm_local else "not_requested", "elapsed_ms": None, "error": None,
        "timeout_seconds": LOCAL_WARM_TIMEOUT if args.warm_local else None,
        "cold_baseline_eligible": not args.warm_local,
        "timing_policy": ("Warm-up is measured separately from question latency." if args.warm_local else
                          "Any initial model load contributes to question latency. Model residency can vary."),
    }
    report = {
        "artifact": "benchmark_results", "format_version": FORMAT_VERSION, "started_at": _timestamp(),
        "finished_at": None, "status": "running", "split": args.split, "development": args.development,
        "provider": args.provider, "cloud_consent": cloud and args.allow_cloud,
        "model": {"requested_tag": model_tag, "effective_tag": None, "digest": None},
        "local_warmup": warmup,
        "settings": _settings(args.provider), "code": _code_info(), "review_sha256": review_hash,
        "planned": [{"id": item["case"]["id"], "dataset": item["case"]["dataset"], "case_digest": item["digest"],
                     "reviewed": item["reviewed_by"] is not None} for item in items],
        "current_question_id": None, "error": None, "results": [],
    }
    _write_new(args.output, report)
    exit_code = 0
    try:
        provider = DeepSeekProvider(model_tag, consent=True) if cloud else OllamaProvider(model_tag)
        report["model"]["effective_tag"] = provider.model
        if not cloud:
            report["model"]["digest"] = _ollama_digest(provider.model)
        if args.warm_local:
            warmup["status"] = "running"
            _checkpoint(args.output, report)
            _warm_local(provider.model, report["settings"], warmup)
        for item in items:
            case = item["case"]
            report["current_question_id"] = case["id"]
            _checkpoint(args.output, report)
            report["results"].append(_evaluate(item, frames[case["dataset"]], provider))
            report["current_question_id"] = None
            _checkpoint(args.output, report)
        report["status"] = "completed"
    except KeyboardInterrupt:
        report.update(status="interrupted", error="The run was interrupted.")
        exit_code = 130
    except Exception as exc:
        report.update(status="failed", error=_safe_error(exc, cloud))
        exit_code = 1
    report["finished_at"] = _timestamp()
    _checkpoint(args.output, report)
    print(f"Saved {len(report['results'])} of {len(items)} question results to {args.output}.")
    return exit_code


def _claim_template(results, results_hash):
    return {
        "artifact": "benchmark_claim_judgments", "format_version": FORMAT_VERSION,
        "results_sha256": results_hash,
        "instructions": ("Read each eligible answer alongside the question, independent reference, and tool trace "
                         "in the results file. Count factual claims and unsupported factual claims. Enter both "
                         "counts and your name when reviewed. Use zero for an answer you reviewed with no claims."),
        "judgments": [{"id": case_id, "reviewed_by": "", "claim_count": None, "unsupported_claim_count": None}
                      for case_id in results],
    }


def _human_counts(judgments, eligible):
    reviewed = claims = unsupported = responses_with_unsupported = 0
    seen = set()
    for item in judgments:
        case_id = item.get("id") if isinstance(item, dict) else None
        if not isinstance(case_id, str) or case_id not in eligible or case_id in seen:
            raise ValueError("Claim judgments must identify distinct eligible question IDs.")
        seen.add(case_id)
        reviewer, total, bad = item.get("reviewed_by"), item.get("claim_count"), item.get("unsupported_claim_count")
        if total is None and bad is None and reviewer == "":
            continue
        if (not isinstance(reviewer, str) or not reviewer.strip()
                or type(total) is not int or type(bad) is not int or not 0 <= bad <= total):
            raise ValueError(f"Provide a reviewer and valid claim counts for {case_id}.")
        reviewed += 1
        claims += total
        unsupported += bad
        responses_with_unsupported += bool(bad)
    return {"eligible_responses": len(eligible), "reviewed_responses": reviewed, "reviewed_claims": claims,
            "unsupported_claims": unsupported, "unsupported_claim_rate": unsupported / claims if claims else None,
            "responses_with_unsupported_claims": responses_with_unsupported,
            "unsupported_response_rate": responses_with_unsupported / reviewed if reviewed else None}


def _summary(args):
    report, results_hash = _read_json(args.results, "benchmark_results")
    results = report["results"]
    eligible = [row["id"] for row in results if row["status"] in REVIEWABLE_STATUSES]
    judgments = []
    if args.judgments is not None:
        artifact, _ = _read_json(args.judgments, "benchmark_claim_judgments")
        if artifact.get("results_sha256") != results_hash:
            raise ValueError("The claim judgments do not match this exact results file.")
        judgments = artifact.get("judgments")
        if not isinstance(judgments, list):
            raise ValueError("The claim review must contain a judgments list.")
    human = _human_counts(judgments, eligible)
    if args.write_judgments is not None:
        _write_new(args.write_judgments, _claim_template(eligible, results_hash))

    measures = {}
    for metric in AUTOMATED_METRICS:
        values = [(row.get("scores") or {}).get(metric) for row in results]
        applicable = [value for value in values if type(value) is bool]
        correct = sum(applicable)
        measures[metric] = {"correct": correct, "applicable": len(applicable),
                            "rate": correct / len(applicable) if applicable else None}
    latencies = [row["latency_ms"] for row in results]
    summary = {
        "split": report["split"], "development": report["development"], "provider": report["provider"],
        "model": report["model"], "status": report["status"], "planned_questions": len(report["planned"]),
        "recorded_questions": len(results), "statuses": dict(Counter(row["status"] for row in results)),
        "automatic_scores": measures, "human_claims": human,
        "latency_ms": {"n": len(latencies), "mean": fmean(latencies) if latencies else None,
                       "median": median(latencies) if latencies else None},
    }
    if "local_warmup" in report:
        summary["local_warmup"] = report["local_warmup"]
    _dump(sys.stdout, summary)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Freeze questions and references for human review.")
    prepare.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.set_defaults(action=_prepare)

    run = commands.add_parser("run", help="Run one reviewed split and checkpoint each result.")
    run.add_argument("--split", choices=("dev", "heldout"), required=True)
    run.add_argument("--provider", choices=("ollama", "deepseek"), required=True)
    run.add_argument("--review", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--model", help="An installed Ollama tag or a supported DeepSeek model.")
    run.add_argument("--development", action="store_true", help="Allow unreviewed dev questions only.")
    run.add_argument("--allow-cloud", action="store_true", help="Consent to send questions, schema, and aggregates to DeepSeek.")
    run.add_argument("--warm-local", action="store_true", help="Load the Ollama model before timing questions.")
    run.set_defaults(action=_run)

    summarize = commands.add_parser("summarize", help="Report scores and separately reviewed unsupported claims.")
    summarize.add_argument("--results", type=Path, required=True)
    summarize.add_argument("--judgments", type=Path, help="A completed claim-judgment artifact for these results.")
    summarize.add_argument("--write-judgments", type=Path, help="Create a fresh claim-judgment form for these results.")
    summarize.set_defaults(action=_summary)

    args = parser.parse_args(argv)
    try:
        return args.action(args)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Benchmark failed. {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
