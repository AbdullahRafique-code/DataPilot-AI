import json
from types import SimpleNamespace

import pandas as pd
import pytest

from evaluation import benchmark


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    cases = [
        {"id": "dev-a", "question": "First dev question", "dataset": "bike", "split": "dev"},
        {"id": "dev-b", "question": "Second dev question", "dataset": "bike", "split": "dev"},
        {"id": "heldout-a", "question": "Held-out question", "dataset": "bike", "split": "heldout"},
    ]
    metadata = SimpleNamespace(filename="day.csv", sha256="file hash", archive_sha256="archive hash",
                               url="https://example.test/data", separator=",")
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    review = tmp_path / "evaluation" / "review.json"
    requests, constructors, references = [], [], []

    def load_public(name, path):
        assert name == "bike"
        assert path.resolve() == data_dir
        return pd.DataFrame({"rides": [4, 6]})

    def reference(case, frame):
        references.append(case["id"])
        return {"expected_numeric": int(frame["rides"].sum())}

    def local(model):
        constructors.append(("ollama", model, False))
        return SimpleNamespace(model=model, is_cloud=False)

    def deepseek(model, *, consent=False):
        constructors.append(("deepseek", model, consent))
        return SimpleNamespace(model=model or "test-deepseek", is_cloud=True)

    def agent(frame, question, provider, **settings):
        requests.append((question, settings))
        return {"answer": "There were 10 rides.", "status": "answered", "trace": [], "latency_ms": 4}

    monkeypatch.setattr(benchmark, "CASES", cases)
    monkeypatch.setattr(benchmark, "DATASETS", {"bike": metadata})
    monkeypatch.setattr(benchmark, "load_public", load_public)
    monkeypatch.setattr(benchmark, "reference", reference)
    monkeypatch.setattr(benchmark, "OllamaProvider", local)
    monkeypatch.setattr(benchmark, "DeepSeekProvider", deepseek)
    monkeypatch.setattr(benchmark, "_ollama_digest", lambda model: "recorded-tag-digest")
    monkeypatch.setattr(benchmark, "verify_model", lambda *args, **kwargs: pytest.fail("Unexpected model verification"))
    monkeypatch.setattr(benchmark, "request_json", lambda *args, **kwargs: pytest.fail("Unexpected Ollama request"))
    monkeypatch.setattr(benchmark, "run_agent", agent)
    monkeypatch.setattr(benchmark, "score", lambda case, reference, result: {"numerical_correct": True})

    assert benchmark.main(["prepare", "--data-dir", str(data_dir), "--out", str(review)]) == 0
    return SimpleNamespace(review=review, data_dir=data_dir, cases=cases, requests=requests,
                           constructors=constructors, references=references)


def run(corpus, output, *options, split="dev", provider="ollama"):
    return benchmark.main(["run", "--split", split, "--provider", provider, "--review", str(corpus.review),
                           "--output", str(output), *options])


def test_prepare_freezes_questions_and_leaves_human_approval_blank(corpus, tmp_path, capsys):
    manifest = read(corpus.review)

    assert [item["case"]["id"] for item in manifest["items"]] == ["dev-a", "dev-b", "heldout-a"]
    assert all(item["reviewed_by"] == item["reviewed_digest"] == "" for item in manifest["items"])
    assert manifest["items"][0]["reference"] == {"expected_numeric": 10}
    assert manifest["items"][0]["dataset"]["sha256"] == "file hash"
    assert manifest["code"]["source_sha256"]["evaluation/cases.py"]
    assert run(corpus, tmp_path / "dev.json") == 1
    assert run(corpus, tmp_path / "heldout.json", "--development", split="heldout") == 1
    assert run(corpus, tmp_path / "heldout.json", split="heldout") == 1
    assert "Human review" in capsys.readouterr().err
    assert not corpus.constructors and not corpus.requests
    assert not (tmp_path / "heldout.json").exists()


def test_heldout_requires_current_digest_and_runs_heldout_only(corpus, tmp_path, capsys):
    manifest = read(corpus.review)
    heldout = manifest["items"][-1]
    heldout.update(reviewed_by="Offline fixture reviewer", reviewed_digest=heldout["digest"])
    heldout["reference"]["expected_numeric"] = 99
    write(corpus.review, manifest)
    output = tmp_path / "heldout.json"
    assert run(corpus, output, split="heldout") == 1
    assert "missing or stale" in capsys.readouterr().err
    assert not corpus.constructors and not output.exists()

    heldout["reference"]["expected_numeric"] = 10
    write(corpus.review, manifest)
    corpus.references.clear()
    assert run(corpus, output, split="heldout") == 0

    assert corpus.references == ["heldout-a"]
    assert [question for question, _ in corpus.requests] == ["Held-out question"]
    result = read(output)
    assert result["development"] is False
    assert result["results"][0]["reviewed_by"] == "Offline fixture reviewer"
    assert result["model"]["digest"] == "recorded-tag-digest"
    assert result["local_warmup"]["status"] == "not_requested"
    assert result["local_warmup"]["cold_baseline_eligible"] is True


def test_cloud_requires_consent_and_uses_the_same_aggregate_policy(corpus, tmp_path):
    output = tmp_path / "cloud.json"
    assert run(corpus, output, "--development", provider="deepseek") == 1
    assert not corpus.constructors and not output.exists()

    assert run(corpus, output, "--development", "--allow-cloud", "--model", "test-model", provider="deepseek") == 0
    assert corpus.constructors == [("deepseek", "test-model", True)]
    assert all(options["aggregate_only"] is True and options["history"] == () for _, options in corpus.requests)
    assert read(output)["settings"]["aggregate_only"] is True
    assert read(output)["model"]["effective_tag"] == "test-model"


def test_warm_local_validates_and_loads_before_question_timing(corpus, tmp_path, monkeypatch):
    output = tmp_path / "warmed.json"
    verified = []

    def verify(model, *, timeout):
        verified.append((model, timeout))

    def load(path, payload, *, timeout):
        assert verified == [("test-local-tag", 1_200)]
        assert path == "/api/chat"
        assert payload == {"model": "test-local-tag", "messages": [], "stream": False,
                           "keep_alive": "15m", "options": {"num_ctx": 4096}}
        assert 0 < timeout <= 1_200
        assert not corpus.requests
        assert read(output)["local_warmup"]["status"] == "running"
        return {"done": True, "done_reason": "load"}

    monkeypatch.setattr(benchmark, "verify_model", verify)
    monkeypatch.setattr(benchmark, "request_json", load)
    assert run(corpus, output, "--development", "--warm-local", "--model", "test-local-tag") == 0

    warmup = read(output)["local_warmup"]
    assert warmup["status"] == "completed"
    assert warmup["elapsed_ms"] >= 0
    assert warmup["timeout_seconds"] == 1_200
    assert warmup["cold_baseline_eligible"] is False
    assert warmup["error"] is None
    assert len(corpus.requests) == 2
    assert all(settings["timeout"] == 600 for _, settings in corpus.requests)


@pytest.mark.parametrize("load_failure", [RuntimeError("model failed to load"), {"done": False}])
def test_failed_warm_local_checkpoints_an_error_without_questions(corpus, tmp_path, monkeypatch, load_failure):
    output = tmp_path / "failed-warmup.json"

    def load(*args, **kwargs):
        if isinstance(load_failure, Exception):
            raise load_failure
        return load_failure

    monkeypatch.setattr(benchmark, "verify_model", lambda model, timeout: None)
    monkeypatch.setattr(benchmark, "request_json", load)
    assert run(corpus, output, "--development", "--warm-local") == 1

    report = read(output)
    assert report["status"] == "failed"
    assert "Ollama warm-up failed" in report["error"]
    assert report["local_warmup"]["status"] == "failed"
    assert report["local_warmup"]["error"]
    assert report["local_warmup"]["elapsed_ms"] >= 0
    assert report["current_question_id"] is None
    assert not report["results"] and not corpus.requests


def test_cloud_rejects_local_warmup_before_dispatch(corpus, tmp_path, capsys):
    output = tmp_path / "cloud-warmup.json"
    assert run(corpus, output, "--development", "--allow-cloud", "--warm-local", provider="deepseek") == 1
    assert "--warm-local is available for Ollama" in capsys.readouterr().err
    assert not corpus.constructors and not corpus.requests and not output.exists()


def test_interrupted_run_preserves_prior_results_and_never_overwrites(corpus, tmp_path, monkeypatch):
    output = tmp_path / "interrupted.json"

    def interrupt_agent(frame, question, provider, **settings):
        if question == "Second dev question":
            checkpoint = read(output)
            assert checkpoint["current_question_id"] == "dev-b"
            assert [row["id"] for row in checkpoint["results"]] == ["dev-a"]
            raise KeyboardInterrupt
        return {"answer": "Some result", "status": "answered", "trace": [], "latency_ms": 2}

    monkeypatch.setattr(benchmark, "run_agent", interrupt_agent)
    assert run(corpus, output, "--development") == 130

    report = read(output)
    assert report["status"] == "interrupted"
    assert report["current_question_id"] == "dev-b"
    assert report["results"][0]["scores"]["numerical_correct"] is True
    original = output.read_bytes()
    assert run(corpus, output, "--development") == 1
    assert output.read_bytes() == original


def test_provider_failure_preserves_question_ids(corpus, tmp_path, monkeypatch):
    def failed(model):
        raise RuntimeError("Provider startup failed")

    monkeypatch.setattr(benchmark, "OllamaProvider", failed)
    output = tmp_path / "failed.json"
    assert run(corpus, output, "--development") == 1

    report = read(output)
    assert report["status"] == "failed"
    assert "Provider startup failed" in report["error"]
    assert [entry["id"] for entry in report["planned"]] == ["dev-a", "dev-b"]
    assert len(report["results"]) == 0


def test_scoring_failure_keeps_the_model_response(corpus, tmp_path, monkeypatch):
    def score(case, reference, response):
        if case["id"] == "dev-b":
            raise ValueError("Invalid score input")
        return {"numerical_correct": True}

    monkeypatch.setattr(benchmark, "score", score)
    output = tmp_path / "score-error.json"
    assert run(corpus, output, "--development") == 0

    first, second = read(output)["results"]
    assert first["scores"]["numerical_correct"] is True
    assert second["answer"] == "There were 10 rides."
    assert second["scores"] is None
    assert "Invalid score input" in second["error"]


def test_summary_counts_only_reviewed_claims_and_binds_to_exact_results(corpus, tmp_path, capsys):
    output, judgments = tmp_path / "dev.json", tmp_path / "claims.json"
    assert run(corpus, output, "--development") == 0
    capsys.readouterr()
    assert benchmark.main(["summarize", "--results", str(output), "--write-judgments", str(judgments)]) == 0
    unreviewed = json.loads(capsys.readouterr().out)
    assert unreviewed["human_claims"]["unsupported_claim_rate"] is None
    assert unreviewed["automatic_scores"]["numerical_correct"]["applicable"] == 2

    form = read(judgments)
    form["judgments"][0].update(reviewed_by="Offline fixture reviewer", claim_count=3, unsupported_claim_count=1)
    write(judgments, form)
    assert benchmark.main(["summarize", "--results", str(output), "--judgments", str(judgments)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["human_claims"] == {
        "eligible_responses": 2, "reviewed_responses": 1, "reviewed_claims": 3, "unsupported_claims": 1,
        "unsupported_claim_rate": pytest.approx(1 / 3), "responses_with_unsupported_claims": 1,
        "unsupported_response_rate": 1,
    }

    output.write_bytes(output.read_bytes() + b"\n")
    assert benchmark.main(["summarize", "--results", str(output), "--judgments", str(judgments)]) == 1
    assert "exact results file" in capsys.readouterr().err
