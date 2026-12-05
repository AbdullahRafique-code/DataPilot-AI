"""Local Streamlit interface for uploading and analyzing tabular data."""

from hashlib import blake2s
from html import escape
from os import getenv
from pathlib import PurePath
from time import perf_counter
from uuid import uuid4

import pandas as pd
import streamlit as st

from datapilot.agent import MAX_QUESTION_CHARS, run_agent
from datapilot.charts import build_figure
from datapilot.dataset import MAX_UPLOAD_BYTES, load_dataset
from datapilot.deepseek import DEFAULT_DEEPSEEK_MODEL, DeepSeekProvider
from datapilot.ollama_local import DEFAULT_MODEL
from datapilot.providers import OllamaProvider
from datapilot.tools import execute_tool


PREVIEW_ROWS = 20
STORED_TURNS = 12
HISTORY_TURNS = 3
OLLAMA = "Ollama (local)"
DEEPSEEK = "DeepSeek (cloud)"
AUTO_QUESTION = (
    "Give a short overview of the supplied profile, including dimensions, missing cells, and duplicate rows. "
    "If useful, make at most two additional analytical tool calls, one at a time. "
    "Use the column kinds to choose an appropriate numeric summary, outlier or correlation check, "
    "or a grouped count for categorical data. Explain what the evidence shows without interpreting "
    "the meaning of codes or making causal claims."
)
SEPARATORS = {",": "Comma (,)", ";": "Semicolon (;)", "\t": "Tab", "|": "Pipe (|)", "Other": "Other"}
STATUS_LABELS = {
    "answered": "Answered", "unsupported": "Unsupported request", "clarification": "Clarification needed",
    "error": "Analysis error", "limit": "Analysis limit reached",
}


def _init_state():
    for key, default in {
        "upload_version": 0, "upload_signature": None, "upload_error": None,
        "dataset": None, "conversation": [], "automatic_analysis": None,
        "deepseek_consent_dataset": None, "deepseek_consent_scope": None,
    }.items():
        st.session_state.setdefault(key, default)


def _clear_conversation():
    st.session_state.conversation = []


def _reset_cloud_consent():
    st.session_state.deepseek_consent = False
    st.session_state.deepseek_consent_dataset = None
    st.session_state.deepseek_consent_scope = None


def _record_cloud_consent():
    if st.session_state.deepseek_consent and st.session_state.dataset is not None:
        st.session_state.deepseek_consent_dataset = st.session_state.upload_signature
        st.session_state.deepseek_consent_scope = uuid4().hex
    else:
        _reset_cloud_consent()


def _cloud_allowed():
    state = st.session_state
    return (state.model_provider == DEEPSEEK and state.get("deepseek_consent") is True
            and state.dataset is not None and state.upload_signature is not None
            and state.deepseek_consent_dataset == state.upload_signature
            and state.deepseek_consent_scope is not None)


def _reset_dataset():
    st.session_state.dataset = None
    st.session_state.automatic_analysis = None
    st.session_state.upload_signature = None
    st.session_state.upload_error = None
    _reset_cloud_consent()
    _clear_conversation()


def _clear_dataset():
    # Rotate the uploader key on the next run. Streamlit owns the upload value.
    st.session_state.upload_version += 1
    _reset_dataset()


def _profile(frame):
    started = perf_counter()
    result = execute_tool(frame, "profile_dataset", {})
    return result, round((perf_counter() - started) * 1_000)


def _sync_upload(upload, separator):
    if upload is None:
        if st.session_state.upload_signature is not None:
            _reset_dataset()
        return

    name = upload.name
    if PurePath(name).suffix.lower() != ".csv":
        separator = ","
    identity = getattr(upload, "file_id", None)
    if identity is None:
        identity = blake2s(upload.getvalue(), digest_size=16).digest()
    signature = (identity, name, separator)
    if signature == st.session_state.upload_signature:
        return

    _reset_dataset()
    st.session_state.upload_signature = signature
    try:
        with st.spinner("Reading the file and computing its profile…", show_time=True):
            if upload.size > MAX_UPLOAD_BYTES:
                raise ValueError(f"The file exceeds {MAX_UPLOAD_BYTES // 1024**2} MiB.")
            frame = load_dataset(upload.getvalue(), name, separator=separator)
            profile, profile_ms = _profile(frame)
            preview = execute_tool(frame, "query_table", {"limit": PREVIEW_ROWS})
        st.session_state.dataset = {
            "name": name, "size": upload.size, "frame": frame, "profile": profile,
            "profile_ms": profile_ms, "preview": preview,
        }
    except (OSError, ValueError) as exc:
        st.session_state.upload_error = str(exc)


def _model_input(label, key, default):
    saved_key = f"selected_{key}"
    model = st.text_input(label, value=st.session_state.get(saved_key, default), max_chars=128, key=key)
    st.session_state[saved_key] = model
    return model.strip()


def _sidebar():
    with st.sidebar:
        st.header("Data and model")
        upload = st.file_uploader("Upload CSV or XLSX", type=["csv", "xlsx"],
                                  key=f"dataset_upload_{st.session_state.upload_version}")
        separator = st.selectbox("CSV separator", list(SEPARATORS), format_func=SEPARATORS.__getitem__,
                                 key="csv_separator", help="Applies to CSV files only.",
                                 on_change=_reset_cloud_consent)
        if separator == "Other":
            separator = st.text_input("Custom CSV separator", max_chars=1, key="custom_csv_separator",
                                      on_change=_reset_cloud_consent)
        st.button("Clear dataset", key="clear_dataset", on_click=_clear_dataset,
                  disabled=upload is None and st.session_state.dataset is None)
        _sync_upload(upload, separator)

        provider_name = st.selectbox("Provider", [OLLAMA, DEEPSEEK], key="model_provider",
                                     on_change=_reset_cloud_consent)
        if provider_name == DEEPSEEK:
            default_model = getenv("DEEPSEEK_MODEL", "").strip() or DEFAULT_DEEPSEEK_MODEL
            model = _model_input("DeepSeek model", "deepseek_model", default_model) or default_model
            st.caption("DeepSeek uses the API key set in the environment running this app.")
        else:
            model = _model_input("Local model tag", "model_tag", DEFAULT_MODEL)
            st.caption("The tag must be installed in Ollama and support tool calling.")

        st.divider()
        st.subheader("Data privacy")
        if provider_name == DEEPSEEK:
            st.warning(
                "DeepSeek receives each submitted question, column names and types, and selected analytical "
                "aggregates. It can also receive recent questions and replies you already exchanged with the "
                "same DeepSeek model during this consent period. Even summaries can reveal sensitive "
                "information. Uploaded files, row previews, chart data, and local conversations stay on this computer."
            )
            st.checkbox("I consent to send data from this dataset to DeepSeek", key="deepseek_consent",
                        on_change=_record_cloud_consent, disabled=st.session_state.dataset is None)
        else:
            st.caption(
                "Questions, column names, and selected tool outputs go to Ollama on this computer. "
                "A table query can include selected row values."
            )
        st.caption("The dataset and conversation are kept in this session’s memory. "
                   "Clearing the dataset also clears its analyses and conversation.")
    return provider_name, model


def _show_table(result):
    data = result["data"]
    table = pd.DataFrame(data["rows"], columns=data["columns"])
    st.dataframe(table, width="stretch", hide_index=True)
    for warning in result["warnings"]:
        st.text(warning)


def _show_dataset(dataset):
    result = dataset["profile"]
    profile = result["data"]
    st.header("Dataset overview")
    st.text(f"{dataset['name']}  ·  {dataset['size'] / 1024:,.1f} KiB")
    for card, label, field in zip(st.columns(4),
                                  ("Rows", "Columns", "Missing cells", "Duplicate rows"),
                                  ("rows", "columns", "missing_cells", "duplicate_rows")):
        card.metric(label, f"{profile[field]:,}")
    with st.expander("Dataset preview", expanded=True):
        _show_table(dataset["preview"])
    with st.expander("Column summary"):
        columns = {
            "name": "Column", "kind": "Type", "count": "Valid", "missing": "Missing",
            "non_finite": "Non-finite", "unique_count": "Unique", "min": "Minimum", "max": "Maximum",
            "mean": "Mean", "median": "Median", "std": "Std. dev.",
        }
        summary = pd.DataFrame(profile["column_summary"])
        summary = summary.reindex(columns=[name for name in columns if name in summary]).rename(columns=columns)
        for column in ("Minimum", "Maximum"):
            if column in summary:
                summary[column] = summary[column].map(lambda cell: str(cell) if pd.notna(cell) else None)
        st.dataframe(summary, width="stretch", hide_index=True)
        for warning in result["warnings"]:
            st.text(warning)


def _run(frame, question, provider_name, model, **options):
    problem = None
    consent_scope = None
    if provider_name == DEEPSEEK:
        if not _cloud_allowed() or frame is not st.session_state.dataset["frame"]:
            problem = "Enable DeepSeek consent for the current dataset first."
        else:
            consent_scope = st.session_state.deepseek_consent_scope
            try:
                provider = DeepSeekProvider(model or None, consent=True)
            except (OSError, RuntimeError, ValueError):
                problem = "Check the DeepSeek model and DEEPSEEK_API_KEY in the app environment."
    elif not model:
        problem = "Enter an installed Ollama model tag in the sidebar."
    else:
        provider = OllamaProvider(model)
    if problem is not None:
        result = {"answer": problem, "status": "error", "trace": [], "latency_ms": 0}
    else:
        result = run_agent(frame, question, provider, **options)
    result = {**result, "provider": provider_name, "model": model}
    if consent_scope is not None and result["status"] in {"answered", "unsupported", "clarification"}:
        result.update(shared_with_cloud=True, deepseek_consent_scope=consent_scope)
    return result


def _automatic_result(dataset, provider_name, model):
    profile = dataset["profile"]
    result = _run(dataset["frame"], AUTO_QUESTION, provider_name, model, initial_profile=profile, max_rounds=2)
    profile_entry = {"tool": "profile_dataset", "arguments": {}, "result": profile,
                     "error": None, "latency_ms": dataset["profile_ms"]}
    trace = result["trace"]
    if trace and trace[0]["tool"] == "profile_dataset" and trace[0]["result"] == profile:
        trace = trace[1:]
    return {**result, "trace": [profile_entry, *trace],
            "latency_ms": dataset["profile_ms"] + result["latency_ms"]}


def _literal_label(value):
    return escape(value, quote=False) if isinstance(value, str) else value


def _show_chart(result, key):
    data = result["data"]
    chart = {**data, "x": _literal_label(data["x"]), "y": _literal_label(data["y"])}
    if chart["kind"] == "box":
        chart["boxes"] = [{**entry, "label": _literal_label(entry["label"])} for entry in data["boxes"]]
    elif chart["kind"] in {"bar", "line", "scatter"}:
        chart["points"] = [{**point, "x": _literal_label(point["x"])} for point in data["points"]]
    st.plotly_chart(build_figure(chart), width="stretch", key=key, config={"displayModeBar": False})
    for warning in result["warnings"]:
        st.text(warning)


def _show_result(result, key):
    status = result["status"]
    status_line = f"{result.get('provider', OLLAMA)}  ·  {STATUS_LABELS[status]}  ·  {result['latency_ms'] / 1000:,.2f} s"
    if status == "error":
        st.error(status_line)
    elif status == "limit":
        st.warning(status_line)
    else:
        st.caption(status_line)
    if result.get("model"):
        st.text(f"Model {result['model']}")
    st.text(result["answer"])
    for position, entry in enumerate(result["trace"]):
        output = entry["result"]
        if output and output["operation"] == "create_chart":
            _show_chart(output, key=f"{key}_chart_{position}")
        elif output and output["operation"] == "query_table":
            _show_table(output)

    trace = result["trace"]
    if trace:
        with st.expander(f"Tool trace ({len(trace)})"):
            for position, entry in enumerate(trace, start=1):
                st.text(f"{position}. {entry['tool']}  ·  {entry['latency_ms']:,} ms")
                st.caption("Arguments")
                st.json(entry["arguments"], expanded=False)
                if entry["result"] is not None:
                    st.caption("Result")
                    st.json(entry["result"], expanded=False)
                if entry["error"]:
                    st.caption("Tool error")
                    st.text(entry["error"])


def _show_automatic_analysis(dataset, provider_name, model, blocked):
    st.header("Automatic analysis")
    if st.button("Run automatic analysis", key="run_automatic_analysis", disabled=blocked) and not blocked:
        with st.spinner(f"Running automatic analysis with {provider_name}…", show_time=True):
            st.session_state.automatic_analysis = _automatic_result(dataset, provider_name, model)
    if st.session_state.automatic_analysis is not None:
        _show_result(st.session_state.automatic_analysis, key="automatic")


def _history_for_provider(conversation, provider_name, model):
    if provider_name == OLLAMA:
        history = [{"question": turn["question"], "answer": turn["answer"]} for turn in conversation
                   if turn.get("provider", OLLAMA) == OLLAMA and turn["status"] not in {"error", "limit"}]
    else:
        scope = st.session_state.deepseek_consent_scope
        history = [{"question": turn["question"], "answer": turn["answer"], "already_shared_with_cloud": True}
                   for turn in conversation if turn.get("provider") == DEEPSEEK and turn.get("model") == model
                   and turn.get("shared_with_cloud") is True and turn.get("deepseek_consent_scope") == scope]
    return history[-HISTORY_TURNS:]


def _show_conversation(dataset, provider_name, model, blocked):
    title, controls = st.columns([3, 1])
    title.header("Ask the data")
    controls.button("Clear conversation", key="clear_conversation", on_click=_clear_conversation,
                    disabled=not st.session_state.conversation, width="stretch")
    conversation = st.session_state.conversation
    for position, turn in enumerate(conversation):
        with st.chat_message("user"):
            st.text(turn["question"])
        with st.chat_message("assistant"):
            _show_result(turn, key=f"chat_{position}")

    question = st.chat_input("Ask about this dataset", key="dataset_question", max_chars=MAX_QUESTION_CHARS,
                             disabled=blocked)
    if not blocked and question is not None and question.strip():
        question = question.strip()
        history = _history_for_provider(conversation, provider_name, model)
        with st.spinner(f"Analyzing with {provider_name}…", show_time=True):
            result = _run(dataset["frame"], question, provider_name, model, history=history)
        st.session_state.conversation = [*conversation, {"question": question, **result}][-STORED_TURNS:]
        st.rerun()


def main():
    st.set_page_config(page_title="DataPilot AI", layout="wide", initial_sidebar_state="expanded")
    st.html("""<style>
    .stApp, .stApp h1, .stApp h2, .stApp h3, .stApp button, .stApp input,
    .stApp [data-testid="stText"] {
        font-family: system-ui, "Segoe UI", sans-serif;
    }
    .stApp [data-testid="stText"] { white-space: pre-wrap; overflow-wrap: anywhere; }
    </style>""")
    _init_state()
    st.title("DataPilot AI")
    provider_name, model = _sidebar()
    if st.session_state.upload_error is not None:
        st.error("The file could not be opened.")
        st.text(st.session_state.upload_error)
    dataset = st.session_state.dataset
    if dataset is None:
        if st.session_state.upload_error is None:
            st.info("Upload a CSV or Excel file from the sidebar to get started.")
        return

    _show_dataset(dataset)
    blocked = provider_name == DEEPSEEK and not _cloud_allowed()
    if blocked:
        st.info("Enable DeepSeek consent in the sidebar to analyze this dataset with DeepSeek.")
    _show_automatic_analysis(dataset, provider_name, model, blocked)
    _show_conversation(dataset, provider_name, model, blocked)


if __name__ == "__main__":
    main()
