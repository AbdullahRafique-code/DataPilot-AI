"""Fetch and verify the three pinned UCI datasets used by the evaluation."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO
from urllib.request import HTTPRedirectHandler, build_opener
from zipfile import BadZipFile, ZipFile

import pandas as pd

from datapilot.dataset import MAX_UPLOAD_BYTES, load_dataset


DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "public"
_MAX_ARCHIVE_BYTES = 32 * 1024**2
_UCI_DOWNLOAD_ROOT = "https://archive.ics.uci.edu/static/public"


@dataclass(frozen=True)
class PublicDataset:
    url: str
    archive_filename: str
    archive_sha256: str
    filename: str
    sha256: str
    members: tuple[str, ...]
    separator: str = ","


DATASETS = {
    "bike": PublicDataset(
        url=f"{_UCI_DOWNLOAD_ROOT}/275/bike%2Bsharing%2Bdataset.zip",
        archive_filename="bike.zip",
        archive_sha256="b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401",
        filename="day.csv",
        sha256="a6bcf826782d3c0fbfdcbeead17cd0884185a0dafe8ff10cd48a874ee7ba18be",
        members=("day.csv",),
    ),
    "student": PublicDataset(
        url=f"{_UCI_DOWNLOAD_ROOT}/320/student%2Bperformance.zip",
        archive_filename="student.zip",
        archive_sha256="82ae9d66437b9808df42e8c89d2bb179c46e9cfbcf06f38abc1d20b3b747e177",
        filename="student-mat.csv",
        sha256="e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80",
        members=("student.zip", "student-mat.csv"),
        separator=";",
    ),
    "retail": PublicDataset(
        url=f"{_UCI_DOWNLOAD_ROOT}/352/online%2Bretail.zip",
        archive_filename="retail.zip",
        archive_sha256="f5385cbb54bbebf7196389109c6b0621faab0c304e3702548165e71c84aede8b",
        filename="Online Retail.xlsx",
        sha256="43465a06f2ccf7c8b5bd2892bc7defb52f97487934fe93b16ae4c3936424676d",
        members=("Online Retail.xlsx",),
    ),
}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _dataset(name: str) -> PublicDataset:
    try:
        return DATASETS[name]
    except KeyError as exc:
        raise ValueError("Dataset must be bike, student, or retail.") from exc


def _read_bounded(stream: BinaryIO, limit: int, label: str) -> bytes:
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"{label} exceeds the size limit.")
    return data


def _check_hash(data: bytes, expected: str, label: str) -> None:
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {label}. Move an unexpected local file aside before fetching again.")


def _verified_file(path: Path, expected: str, limit: int) -> bytes:
    with path.open("rb") as source:
        data = _read_bounded(source, limit, path.name)
    _check_hash(data, expected, path.name)
    return data


def _download_archive(url: str) -> bytes:
    with build_opener(_NoRedirect).open(url, timeout=45) as response:
        return _read_bounded(response, _MAX_ARCHIVE_BYTES, "UCI archive")


def _extract_member(data: bytes, member: str, limit: int) -> bytes:
    try:
        with ZipFile(BytesIO(data)) as archive:
            entries = [entry for entry in archive.infolist() if entry.filename == member]
            if len(entries) != 1 or entries[0].is_dir():
                raise ValueError(f"Expected one UCI archive member named {member!r}.")
            entry = entries[0]
            if entry.file_size > limit:
                raise ValueError(f"UCI archive member {member!r} exceeds the size limit.")
            with archive.open(entry) as source:
                return _read_bounded(source, limit, member)
    except (BadZipFile, NotImplementedError, RuntimeError) as exc:
        raise ValueError(f"Could not read UCI archive member {member!r}.") from exc


def _write_atomically(path: Path, data: bytes) -> None:
    with TemporaryDirectory(dir=path.parent, prefix=".dataset-") as directory:
        temporary = Path(directory) / path.name
        temporary.write_bytes(data)
        temporary.replace(path)


def fetch_public(name: str, data_dir: str | Path = DEFAULT_DATA_DIR) -> Path:
    """Download a missing official archive and write its verified table member."""
    spec = _dataset(name)
    directory = Path(data_dir)
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / spec.archive_filename
    target = directory / spec.filename

    if target.exists():
        _verified_file(target, spec.sha256, MAX_UPLOAD_BYTES)
    if archive.exists():
        data = _verified_file(archive, spec.archive_sha256, _MAX_ARCHIVE_BYTES)
    else:
        data = _download_archive(spec.url)
        _check_hash(data, spec.archive_sha256, spec.archive_filename)
        _write_atomically(archive, data)

    if not target.exists():
        for position, member in enumerate(spec.members):
            final = position == len(spec.members) - 1
            data = _extract_member(data, member, MAX_UPLOAD_BYTES if final else _MAX_ARCHIVE_BYTES)
        _check_hash(data, spec.sha256, spec.filename)
        _write_atomically(target, data)
    return target


def load_public(name: str, data_dir: str | Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Load the full pinned table with the application's normal dataset parser."""
    spec = _dataset(name)
    path = Path(data_dir) / spec.filename
    try:
        data = _verified_file(path, spec.sha256, MAX_UPLOAD_BYTES)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing {path}. Run python -m evaluation.datasets to fetch the data.") from exc
    return load_dataset(data, spec.filename, separator=spec.separator)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch the pinned UCI evaluation datasets.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--dataset", choices=DATASETS, action="append", help="Fetch this dataset. Repeat to select several.")
    args = parser.parse_args(argv)
    try:
        for name in args.dataset or DATASETS:
            path = fetch_public(name, args.data_dir)
            print(f"{name}: verified {path}")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Dataset setup failed. {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
