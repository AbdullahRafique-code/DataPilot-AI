from copy import deepcopy
from io import BytesIO
import json
from pathlib import Path
from uuid import uuid4

from openpyxl import Workbook
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from datapilot import providers


APP = Path(__file__).resolve().parents[1] / "app.py"
FIRST_CSV = b"Code,Amount\n0007,2\n0008,9\n"
SECOND_CSV = b"Group,Score\nred,4\nblue,6\ngreen,8\n"
LOCAL = "Ollama (local)"
CLOUD = "DeepSeek (cloud)"


@pytest.fixture
def offline_provider(monkeypatch):
    requests = []

    class TestProvider(providers.OllamaProvider):
        def chat(self, messages, tools, timeout):
            requests.append((self.model, deepcopy(messages)))
            feedback = next((message for message in reversed(messages) if message["role"] == "tool"), None)
            if feedback is not None:
                result = json.loads(feedback["content"])
                assert result["operation"] == "profile_dataset"
                return {"role": "assistant", "content": f"ANSWER: There are {result['data']['rows']} rows."}
            assert any(tool["function"]["name"] == "profile_dataset" for tool in tools)
            return {"role": "assistant", "content": "", "tool_calls": [
                {"id": "profile-call", "function": {"name": "profile_dataset", "arguments": {}}},
            ]}

    monkeypatch.setattr(providers, "OllamaProvider", TestProvider)
    return requests


@pytest.fixture
def offline_cloud(monkeypatch, offline_provider):
    from datapilot import deepseek

    initializations = []

    class TestDeepSeekProvider(providers.OllamaProvider):
        is_cloud = True

        def __init__(self, model=None, *, consent=False):
            initializations.append((model, consent))
            assert consent is True
            super().__init__(model)

    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-ui-test")
    monkeypatch.setattr(deepseek, "DeepSeekProvider", TestDeepSeekProvider)
    return initializations, offline_provider


@pytest.fixture
def upload(monkeypatch):
    if hasattr(AppTest, "file_uploader"):
        def select_file(app, name, content, mime_type="text/csv"):
            app.file_uploader[0].set_value((name, content, mime_type))

        return select_file

    # Older supported Streamlit versions render uploads without AppTest controls.
    from streamlit.proto.Common_pb2 import FileURLs
    from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec

    selected = {}
    original = st.file_uploader

    def file_uploader(*args, **kwargs):
        original(*args, **kwargs)
        return selected.get(kwargs.get("key"))

    monkeypatch.setattr(st, "file_uploader", file_uploader)

    def select_file(app, name, content, mime_type="text/csv"):
        record = UploadedFileRec(uuid4().hex, name, mime_type, content)
        selected["dataset_upload_0"] = UploadedFile(record, FileURLs())

    return select_file


def _app():
    return AppTest.from_file(str(APP), default_timeout=20).run()


def _rendered_text(app):
    return "\n".join(element.value for element in app.text)


def test_app_starts_without_data_in_local_mode(offline_provider):
    app = _app()

    assert not app.exception
    assert [title.value for title in app.title] == ["DataPilot AI"]
    assert [widget.proto.label for widget in app.get("file_uploader")] == ["Upload CSV or XLSX"]
    assert app.selectbox(key="model_provider").value == LOCAL
    assert app.text_input(key="model_tag").value == "gemma4:e4b"
    assert app.session_state["dataset"] is None
    assert not app.dataframe
    assert not app.chat_input
    assert not offline_provider


def test_app_can_recover_from_invalid_csv_and_use_a_custom_separator(upload, offline_provider):
    app = _app()
    upload(app, "invalid.csv", b"Code,Code\n1,2\n")
    app.run()
    assert not app.exception
    assert app.error
    assert "Column headings must be unique." in _rendered_text(app)
    assert app.session_state["dataset"] is None

    app.selectbox(key="csv_separator").set_value("Other").run()
    upload(app, "customers.csv", b"Code~Amount\n0007~2\n0008~9\n")
    app.text_input(key="custom_csv_separator").set_value("~").run()

    assert not app.exception
    assert not app.error
    assert app.session_state["dataset"]["name"] == "customers.csv"
    previews = [table.value for table in app.dataframe if list(table.value.columns) == ["Code", "Amount"]]
    assert len(previews) == 1
    assert previews[0]["Code"].tolist() == ["0007", "0008"]
    assert previews[0]["Amount"].tolist() == [2, 9]
    assert {metric.label: metric.value for metric in app.metric} == {
        "Rows": "2", "Columns": "2", "Missing cells": "0", "Duplicate rows": "0",
    }
    assert not offline_provider


def test_app_previews_an_uploaded_xlsx_workbook(upload, offline_provider):
    workbook = Workbook()
    workbook.active.append(["Category", "Score"])
    workbook.active.append(["sample", 13])
    raw = BytesIO()
    workbook.save(raw)
    app = _app()
    upload(app, "workbook.xlsx", raw.getvalue(),
           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    app.run()

    assert not app.exception
    assert not app.error
    assert app.session_state["dataset"]["name"] == "workbook.xlsx"
    assert any(list(table.value.columns) == ["Category", "Score"] for table in app.dataframe)
    assert not offline_provider


def test_app_runs_automatic_analysis_and_chat_with_the_selected_local_model(upload, offline_provider):
    app = _app()
    upload(app, "first.csv", FIRST_CSV)
    app.run()
    assert not offline_provider

    app.text_input(key="model_tag").set_value("local-test:1b").run()
    app.button(key="run_automatic_analysis").click().run()

    assert not app.exception
    assert app.session_state["automatic_analysis"]["answer"] == "There are 2 rows."
    assert app.session_state["automatic_analysis"]["status"] == "answered"
    assert "There are 2 rows." in _rendered_text(app)
    assert [model for model, _ in offline_provider] == ["local-test:1b"] * 2

    first_question = "How many records were uploaded?"
    second_question = "Please restate the number from my previous question."
    app.chat_input(key="dataset_question").set_value(first_question).run()
    app.chat_input(key="dataset_question").set_value(second_question).run()

    assert not app.exception
    assert [record["question"] for record in app.session_state["conversation"]] == [first_question, second_question]
    assert all(record["answer"] == "There are 2 rows." for record in app.session_state["conversation"])
    assert first_question in _rendered_text(app)
    assert first_question in offline_provider[-2][1][-1]["content"]

    app.button(key="clear_conversation").click().run()

    assert app.session_state["conversation"] == []
    assert app.session_state["dataset"]["name"] == "first.csv"
    assert first_question not in _rendered_text(app)


def test_app_replacement_and_clear_remove_previous_dataset_results(upload, offline_provider):
    app = _app()
    upload(app, "first.csv", FIRST_CSV)
    app.run()
    first_question = "How many rows are in the original file?"
    app.button(key="run_automatic_analysis").click().run()
    app.chat_input(key="dataset_question").set_value(first_question).run()
    assert app.session_state["conversation"]
    assert app.session_state["automatic_analysis"] is not None

    upload(app, "second.csv", SECOND_CSV)
    app.run()

    assert not app.exception
    assert app.session_state["dataset"]["name"] == "second.csv"
    assert app.session_state["conversation"] == []
    assert app.session_state["automatic_analysis"] is None
    assert first_question not in _rendered_text(app)

    app.chat_input(key="dataset_question").set_value("How many rows are in the new file?").run()
    assert app.session_state["conversation"][0]["answer"] == "There are 3 rows."
    assert first_question not in offline_provider[-2][1][-1]["content"]

    app.button(key="clear_dataset").click().run()

    assert not app.exception
    assert app.session_state["dataset"] is None
    assert app.session_state["conversation"] == []
    assert app.session_state["automatic_analysis"] is None
    assert not app.dataframe
    app.run()
    assert app.session_state["dataset"] is None


def test_app_requires_cloud_consent_and_revokes_it_when_switching_provider(upload, offline_cloud):
    initializations, requests = offline_cloud
    app = _app()
    upload(app, "customers.csv", FIRST_CSV)
    app.run()
    local_question = "A previous local question about the invoice register"
    app.chat_input(key="dataset_question").set_value(local_question).run()

    app.selectbox(key="model_provider").set_value(CLOUD).run()
    assert not app.exception
    assert app.text_input(key="deepseek_model").value == "deepseek-ui-test"
    assert app.checkbox(key="deepseek_consent").value is False
    assert app.button(key="run_automatic_analysis").proto.disabled
    assert app.chat_input(key="dataset_question").proto.disabled
    assert initializations == []

    app.checkbox(key="deepseek_consent").set_value(True).run()
    assert not app.button(key="run_automatic_analysis").proto.disabled
    assert not app.chat_input(key="dataset_question").proto.disabled
    assert initializations == []
    cloud_question = "Count the rows in this dataset"
    app.chat_input(key="dataset_question").set_value(cloud_question).run()

    assert not app.exception
    assert initializations == [("deepseek-ui-test", True)]
    assert app.session_state["conversation"][-1]["provider"] == CLOUD
    assert app.session_state["conversation"][-1]["answer"] == "There are 2 rows."
    assert app.session_state["conversation"][-1]["shared_with_cloud"] is True
    cloud_messages = json.dumps([messages for model, messages in requests if model == "deepseek-ui-test"])
    assert cloud_question in cloud_messages
    assert local_question not in cloud_messages
    assert "customers.csv" not in cloud_messages
    assert "0007" not in cloud_messages and "0008" not in cloud_messages

    follow_up = "Restate the row count from this cloud conversation"
    app.chat_input(key="dataset_question").set_value(follow_up).run()
    assert not app.exception
    assert cloud_question in requests[-2][1][-1]["content"]
    assert local_question not in requests[-2][1][-1]["content"]

    app.selectbox(key="model_provider").set_value(LOCAL).run()
    assert not app.chat_input(key="dataset_question").proto.disabled
    app.selectbox(key="model_provider").set_value(CLOUD).run()

    assert not app.exception
    assert app.checkbox(key="deepseek_consent").value is False
    assert app.button(key="run_automatic_analysis").proto.disabled
    assert app.chat_input(key="dataset_question").proto.disabled
    assert initializations == [("deepseek-ui-test", True)] * 2

    app.checkbox(key="deepseek_consent").set_value(True).run()
    app.chat_input(key="dataset_question").set_value("Give the row count in a new cloud turn").run()
    assert not app.exception
    assert cloud_question not in requests[-2][1][-1]["content"]
    assert follow_up not in requests[-2][1][-1]["content"]


def test_app_cloud_consent_is_bound_to_one_dataset(upload, offline_cloud):
    initializations, _ = offline_cloud
    app = _app()
    app.selectbox(key="model_provider").set_value(CLOUD).run()
    assert app.checkbox(key="deepseek_consent").proto.disabled

    upload(app, "first.csv", FIRST_CSV)
    app.run()
    app.checkbox(key="deepseek_consent").set_value(True).run()
    assert not app.button(key="run_automatic_analysis").proto.disabled

    upload(app, "first.csv", SECOND_CSV)
    app.run()

    assert not app.exception
    assert app.session_state["dataset"]["profile"]["data"]["rows"] == 3
    assert app.checkbox(key="deepseek_consent").value is False
    assert app.button(key="run_automatic_analysis").proto.disabled
    assert app.chat_input(key="dataset_question").proto.disabled
    assert initializations == []

    app.checkbox(key="deepseek_consent").set_value(True).run()
    app.button(key="run_automatic_analysis").click().run()

    assert not app.exception
    assert app.session_state["automatic_analysis"]["provider"] == CLOUD
    assert app.session_state["automatic_analysis"]["answer"] == "There are 3 rows."
    assert initializations == [("deepseek-ui-test", True)]
