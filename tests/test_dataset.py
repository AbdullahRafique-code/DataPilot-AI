from datetime import datetime
from io import BytesIO
import json
from zipfile import ZipFile

from openpyxl import Workbook
import pandas as pd
import pytest

from datapilot import dataset


def test_csv_reads_bom_quotes_and_explicit_separator():
    frame = dataset.load_dataset(
        '\ufeff Code ;Amount;Recorded;Label\r\n0008;1.25;2026-10-01;"NA;local"\r\n'
        '0100;;2026-10-02T16:30;"a multiline\r\nlabel"\r\n'.encode(),
        "sample.CSV",
        separator=";",
    )

    assert dataset.dataset_schema(frame) == [
        {"name": " Code ", "kind": "categorical"},
        {"name": "Amount", "kind": "numeric"},
        {"name": "Recorded", "kind": "datetime"},
        {"name": "Label", "kind": "categorical"},
    ]
    assert frame[" Code "].tolist() == ["0008", "0100"]
    assert frame["Label"].tolist() == ["NA;local", "a multiline\r\nlabel"]
    assert frame["Amount"].isna().tolist() == [False, True]
    stats, notes = dataset.column_stats_data(frame, "Recorded")
    assert stats["min"] == "2026-10-01T00:00:00"
    assert stats["max"] == "2026-10-02T16:30:00"
    assert not notes


def test_csv_only_empty_fields_are_missing_and_text_is_preserved():
    frame = dataset.load_dataset(b'Label,Quantity\nNA,1\n"  ",2\nnull,\n\n,\nNA,1\n', "sample.csv")

    assert frame["Label"].iloc[[0, 1, 2, 5]].tolist() == ["NA", "  ", "null", "NA"]
    assert frame["Label"].isna().tolist() == [False, False, False, True, True, False]
    result, notes = dataset.profile_data(frame)
    assert result == {
        "rows": 6,
        "columns": 2,
        "duplicate_rows": 2,
        "missing_cells": 5,
        "column_summary": [
            {"name": "Label", "kind": "categorical", "count": 4, "missing": 2, "unique_count": 3},
            {"name": "Quantity", "kind": "numeric", "count": 3, "missing": 3,
             "non_finite": 0, "min": 1, "max": 2, "mean": 4 / 3, "median": 1.0,
             "std": pytest.approx((1 / 3) ** 0.5)},
        ],
    }
    assert not notes
    serialized = json.dumps(result, allow_nan=False)
    assert '"NA"' not in serialized and '"null"' not in serialized


def test_csv_keeps_mixed_data_and_large_integer_text_without_rounding():
    frame = dataset.load_dataset(
        b"Code,Mixed,BigInteger,OutOfRange,BadDate\n"
        b"01,8,9007199254740993,9223372036854775808,2026-02-30\n"
        b"2,NA,,1,2026-03-15\n",
        "sample.csv",
    )

    assert frame["Code"].tolist() == ["01", "2"]
    assert frame["Mixed"].tolist() == ["8", "NA"]
    assert int(frame["BigInteger"].iloc[0]) == 9_007_199_254_740_993
    assert frame["OutOfRange"].tolist() == ["9223372036854775808", "1"]
    assert frame["BadDate"].tolist() == ["2026-02-30", "2026-03-15"]


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"", "empty"),
        (b"a,b\n1,\xff", "UTF-8"),
        (b"a,b\n1,\x00", "null byte"),
        (b"a,a\n1,2", "unique"),
        (b"a, \n1,2", "nonblank"),
        (b"a" * 257 + b"\n1", "at most 256"),
        (b"a,b\n1\n", "1 fields. Expected 2"),
        (b"a,b\n1,2,3\n", "3 fields. Expected 2"),
        (b'a,b\n1,"unfinished', "Invalid CSV"),
    ],
)
def test_csv_rejects_invalid_data(raw, message):
    with pytest.raises(ValueError, match=message):
        dataset.load_dataset(raw, "sample.csv")


def test_csv_enforces_upload_and_table_limits(monkeypatch):
    with pytest.raises(ValueError, match=r"\.csv or \.xlsx"):
        dataset.load_dataset(b"a", "sample.txt")
    with pytest.raises(ValueError, match="separator"):
        dataset.load_dataset(b"a", "sample.csv", separator="::")

    monkeypatch.setattr(dataset, "MAX_ROWS", 1)
    with pytest.raises(ValueError, match="data rows"):
        dataset.load_dataset(b"a\n1\n2", "sample.csv")
    monkeypatch.setattr(dataset, "MAX_CELLS", 1)
    with pytest.raises(ValueError, match="cells"):
        dataset.load_dataset(b"a,b\n1,2", "sample.csv")
    monkeypatch.setattr(dataset, "MAX_COLUMNS", 1)
    with pytest.raises(ValueError, match="columns"):
        dataset.load_dataset(b"a,b\n1,2", "sample.csv")
    monkeypatch.setattr(dataset, "MAX_UPLOAD_BYTES", 1)
    with pytest.raises(ValueError, match="upload exceeds"):
        dataset.load_dataset(b"abcd", "sample.csv")


def _workbook_bytes(workbook):
    result = BytesIO()
    workbook.save(result)
    return result.getvalue()


def test_xlsx_reads_first_worksheet_and_keeps_input_values():
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["ID", "Quantity", "Recorded", "Label", "Expression"])
    sheet.append(["0007", 2.5, datetime(2026, 10, 1, 9), "NA", "=1+1"])
    sheet.append([])
    sheet.append(["0008", -3, datetime(2026, 10, 2, 15), None, "literal"])
    workbook.create_sheet("Second").append(["Ignored"])

    frame = dataset.load_dataset(_workbook_bytes(workbook), "sample.xlsx")
    profile, notes = dataset.profile_data(frame)

    assert frame["ID"].iloc[[0, 2]].tolist() == ["0007", "0008"]
    assert frame["Label"].iloc[0] == "NA"
    assert frame["Expression"].iloc[[0, 2]].tolist() == ["=1+1", "literal"]
    assert frame.iloc[1].isna().all()
    assert profile["rows"] == 3 and profile["missing_cells"] == 6
    assert profile["column_summary"][1]["mean"] == -0.25
    assert profile["column_summary"][2]["kind"] == "datetime"
    assert profile["column_summary"][2]["max"] == "2026-10-02T15:00:00"
    assert not notes


@pytest.mark.parametrize(
    ("headings", "row", "message"),
    [
        (["Name", "Name"], [1, 2], "unique"),
        (["Name", None, "Other"], [1, 2, 3], "nonblank text heading"),
        (["Name"], [1, 2], "without a heading"),
    ],
)
def test_xlsx_rejects_ambiguous_headings_and_unheaded_data(headings, row, message):
    workbook = Workbook()
    workbook.active.append(headings)
    workbook.active.append(row)

    with pytest.raises(ValueError, match=message):
        dataset.load_dataset(_workbook_bytes(workbook), "sample.xlsx")


def test_xlsx_does_not_trust_stored_dimensions():
    workbook = Workbook()
    workbook.active.append(["Name", "Amount"])
    workbook.active.append(["hello", 15])
    result = BytesIO()
    with ZipFile(BytesIO(_workbook_bytes(workbook))) as source, ZipFile(result, "w") as target:
        for name in source.namelist():
            content = source.read(name)
            if name == "xl/worksheets/sheet1.xml":
                assert b'ref="A1:B2"' in content
                content = content.replace(b'ref="A1:B2"', b'ref="A1:A1"')
            target.writestr(name, content)

    frame = dataset.load_dataset(result.getvalue(), "sample.xlsx")

    assert list(frame.columns) == ["Name", "Amount"]
    assert frame["Amount"].tolist() == [15]


def test_xlsx_enforces_archive_limits(monkeypatch):
    with pytest.raises(ValueError, match="Could not read the XLSX"):
        dataset.load_dataset(b"not a workbook", "sample.xlsx")

    workbook = Workbook()
    workbook.active.append(["Name"])
    raw = _workbook_bytes(workbook)
    monkeypatch.setattr(dataset, "MAX_XLSX_EXPANDED_BYTES", 32)
    with pytest.raises(ValueError, match="expanded XLSX archive"):
        dataset.load_dataset(raw, "sample.xlsx")


def test_xlsx_enforces_sparse_row_limit(monkeypatch):
    workbook = Workbook()
    workbook.active["A1"] = "Name"
    workbook.active["A5"] = "value"
    monkeypatch.setattr(dataset, "MAX_ROWS", 3)
    with pytest.raises(ValueError, match="data rows"):
        dataset.load_dataset(_workbook_bytes(workbook), "sample.xlsx")


def test_profile_excludes_non_finite_numeric_values_without_leaking_raw_text():
    frame = pd.DataFrame({"Quantity": [1.5, float("inf"), float("nan")],
                          "Label": ["confidential-item", "second", "confidential-item"]})

    stats, notes = dataset.column_stats_data(frame, "Quantity")
    assert stats == {"column": "Quantity", "kind": "numeric", "count": 1, "missing": 1,
                     "non_finite": 1, "min": 1.5, "max": 1.5, "mean": 1.5,
                     "median": 1.5, "std": None}
    assert notes
    profile, profile_notes = dataset.profile_data(frame)
    assert profile_notes == notes
    assert "confidential-item" not in json.dumps(profile, allow_nan=False)
    with pytest.raises(ValueError, match="Unknown column"):
        dataset.column_stats_data(frame, "Missing")
