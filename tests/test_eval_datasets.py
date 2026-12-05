from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from evaluation import datasets


def _archive(**members):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as package:
        for name, content in members.items():
            package.writestr(name, content)
    return buffer.getvalue()


@pytest.fixture
def student_fixture(monkeypatch):
    table = b"school;G3\nGP;12\nMS;16\n"
    nested = _archive(**{"student-mat.csv": table, "student-por.csv": b"other table"})
    source = _archive(**{"student.zip": nested, "README.txt": b"documentation"})
    spec = replace(datasets.DATASETS["student"], archive_sha256=sha256(source).hexdigest(),
                   sha256=sha256(table).hexdigest())
    monkeypatch.setitem(datasets.DATASETS, "student", spec)
    return spec, source, table


def test_nested_archive_download_writes_only_selected_table(tmp_path, monkeypatch, student_fixture):
    spec, archive, table = student_fixture
    download = Mock(return_value=archive)
    monkeypatch.setattr(datasets, "_download_archive", download)

    result = datasets.fetch_public("student", tmp_path)

    download.assert_called_once_with(spec.url)
    assert result.read_bytes() == table
    assert {item.name for item in tmp_path.iterdir()} == {"student.zip", "student-mat.csv"}
    data = datasets.load_public("student", tmp_path)
    assert list(data.columns) == ["school", "G3"]
    assert data["G3"].tolist() == [12, 16]


def test_verified_archive_is_reused_without_network(tmp_path, monkeypatch, student_fixture):
    spec, archive, table = student_fixture
    (tmp_path / spec.archive_filename).write_bytes(archive)
    download = Mock(side_effect=AssertionError("The cached archive should be reused."))
    monkeypatch.setattr(datasets, "_download_archive", download)

    target = datasets.fetch_public("student", tmp_path)
    assert target.read_bytes() == table
    assert datasets.fetch_public("student", tmp_path) == target
    download.assert_not_called()


def test_wrong_download_checksum_stops_before_writing(tmp_path, monkeypatch, student_fixture):
    monkeypatch.setattr(datasets, "_download_archive", Mock(return_value=b"other content"))

    with pytest.raises(ValueError, match=r"SHA-256 mismatch for student\.zip"):
        datasets.fetch_public("student", tmp_path)

    assert list(tmp_path.iterdir()) == []


def test_wrong_member_checksum_stops_before_writing_table(tmp_path, monkeypatch, student_fixture):
    spec, _, _ = student_fixture
    nested = _archive(**{"student-mat.csv": b"bad member"})
    source = _archive(**{"student.zip": nested})
    monkeypatch.setitem(datasets.DATASETS, "student", replace(spec, archive_sha256=sha256(source).hexdigest()))
    monkeypatch.setattr(datasets, "_download_archive", Mock(return_value=source))

    with pytest.raises(ValueError, match=r"SHA-256 mismatch for student-mat\.csv"):
        datasets.fetch_public("student", tmp_path)

    assert not (tmp_path / spec.filename).exists()


def test_loading_detects_modified_member(tmp_path, student_fixture):
    spec, _, _ = student_fixture
    modified = tmp_path / spec.filename
    modified.write_bytes(b"school;G3\nGP;99\n")

    with pytest.raises(ValueError, match=r"SHA-256 mismatch for student-mat\.csv"):
        datasets.load_public("student", tmp_path)

    assert modified.read_bytes() == b"school;G3\nGP;99\n"


def test_cli_fetches_all_datasets_by_default(tmp_path, monkeypatch, capsys):
    fetch = Mock(side_effect=lambda name, path: path / datasets.DATASETS[name].filename)
    monkeypatch.setattr(datasets, "fetch_public", fetch)

    assert datasets.main(["--data-dir", str(tmp_path)]) == 0

    assert [item.args for item in fetch.call_args_list] == [(name, tmp_path) for name in ("bike", "student", "retail")]
    assert "retail: verified" in capsys.readouterr().out
