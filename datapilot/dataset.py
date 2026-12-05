"""Read CSV and XLSX as tables and compute local, aggregate-only profiles.

The first record is the header. Names are exact, nonblank and unique. Blank
records are retained with all fields marked missing. Empty fields in a record
are missing. Text such as "NA" and whitespace is preserved. A CSV column is
interpreted as numeric or datetime only when every nonempty field matches the
supported syntax. Numeric-looking text with leading zeros and mixed columns
stay as text. Whole numbers use signed 64-bit integers and decimals use
floating-point numbers. ISO dates and timezone-free timestamps are recognized.

For XLSX, only the first worksheet is read. Cells keep their stored values
and ordinary formula expressions stay as text. Advanced formula cell types
are unsupported. Table and archive limits bound file size, shape and expansion.
"""

from collections.abc import Iterator, Sequence
import csv
from datetime import date, time, timedelta
from io import BytesIO, TextIOWrapper
import math
from pathlib import PurePath
import re
from statistics import mean, stdev
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile
import zlib

import numpy as np
import pandas as pd
from pandas.api.types import (
    infer_dtype, is_datetime64_any_dtype, is_float_dtype, is_integer_dtype,
)


MAX_UPLOAD_BYTES = 32 * 1024**2
MAX_ROWS = 600_000
MAX_COLUMNS = 256
MAX_COLUMN_NAME_LENGTH = 256
MAX_CELLS = 5_000_000
MAX_XLSX_EXPANDED_BYTES = 320 * 1024**2
MAX_XLSX_METADATA_BYTES = 32 * 1024**2
MAX_XLSX_MEMBERS = 512

_INTEGER = re.compile(r"[+-]?(?:0|[1-9][0-9]*)")
_NUMBER = re.compile(r"[+-]?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_ISO_DATE = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]{1,9})?)?)?"
)


def load_dataset(raw: bytes, filename: str, separator: str = ",") -> pd.DataFrame:
    """Load an in-memory table, raising ValueError on an unsupported or invalid upload."""
    extension = PurePath(filename).suffix.lower()
    if extension not in {".csv", ".xlsx"}:
        raise ValueError("Upload a .csv or .xlsx file.")
    if not raw:
        raise ValueError("The uploaded file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError(f"The upload exceeds {MAX_UPLOAD_BYTES // 1024**2} MiB.")

    if extension == ".csv":
        dataset = _read_csv(raw, separator)
        for name in dataset:
            dataset[name] = _infer_csv_column(dataset[name])
    else:
        dataset = _read_xlsx(raw)
        for name in dataset:
            dataset[name] = _infer_excel_column(dataset[name])
    return dataset


def _read_table(rows: Iterator[Sequence[object]], *, csv_format: bool) -> pd.DataFrame:
    header = list(next(rows, ()))
    if not csv_format:
        while header and header[-1] is None:
            header.pop()
    if not header or any(not isinstance(name, str) or not name.strip() for name in header):
        raise ValueError("The first row must contain a nonblank text heading for each column.")
    if len(header) > MAX_COLUMNS:
        raise ValueError(f"The table exceeds {MAX_COLUMNS:,} columns.")
    if any(len(name) > MAX_COLUMN_NAME_LENGTH for name in header):
        raise ValueError(f"Column headings must be at most {MAX_COLUMN_NAME_LENGTH} characters.")
    if len(set(header)) != len(header):
        raise ValueError("Column headings must be unique.")

    width = len(header)
    records = []
    for position, row in enumerate(rows, start=2):
        if position > MAX_ROWS + 1:
            raise ValueError(f"The table exceeds {MAX_ROWS:,} data rows.")
        if csv_format:
            if row and len(row) != width:
                raise ValueError(f"CSV record {position:,} has {len(row):,} fields. Expected {width:,}.")
        else:
            if len(row) > MAX_COLUMNS:
                raise ValueError(f"XLSX row {position:,} exceeds {MAX_COLUMNS:,} columns.")
            if any(value is not None for value in row[width:]):
                raise ValueError(f"XLSX row {position:,} has data in a column without a heading.")
            if any(not isinstance(value, (str, int, float, date, time, timedelta))
                   for value in row if value is not None):
                raise ValueError(f"XLSX row {position:,} contains an unsupported cell value.")
        if (len(records) + 1) * width > MAX_CELLS:
            raise ValueError(f"The table exceeds {MAX_CELLS:,} cells.")
        record = [value if value != "" else None for value in row[:width]]
        record.extend([None] * (width - len(record)))
        records.append(record)
    return pd.DataFrame(records, columns=header, dtype=object)


def _read_csv(raw: bytes, separator: str) -> pd.DataFrame:
    if not isinstance(separator, str) or len(separator) != 1 or separator in '\r\n\x00"':
        raise ValueError("The CSV separator must be one character other than a quote or line break.")
    if b"\x00" in raw:
        raise ValueError("The CSV contains a null byte. Save it as UTF-8 text.")
    try:
        with TextIOWrapper(BytesIO(raw), encoding="utf-8-sig", newline="") as source:
            return _read_table(csv.reader(source, delimiter=separator, strict=True), csv_format=True)
    except UnicodeDecodeError as exc:
        raise ValueError("The CSV is not UTF-8 text.") from exc
    except csv.Error as exc:
        raise ValueError(f"Invalid CSV: {exc}.") from exc


def _read_xlsx(raw: bytes) -> pd.DataFrame:
    from defusedxml.common import DefusedXmlException
    from openpyxl import load_workbook
    from openpyxl.utils.exceptions import InvalidFileException

    try:
        with ZipFile(BytesIO(raw)) as archive:
            members = archive.infolist()
            names = {member.filename for member in members}
            if len(members) > MAX_XLSX_MEMBERS or len(names) != len(members):
                raise ValueError("The XLSX archive has too many members or duplicate member names.")
            if any(member.flag_bits & 1 for member in members):
                raise ValueError("Encrypted XLSX files are unsupported.")
            if any(member.compress_type not in {ZIP_STORED, ZIP_DEFLATED} for member in members):
                raise ValueError("The XLSX archive uses an unsupported compression method.")
            total_size = sum(member.file_size for member in members)
            metadata_size = sum(member.file_size for member in members
                                if not member.filename.startswith("xl/worksheets/"))
            if total_size > MAX_XLSX_EXPANDED_BYTES or metadata_size > MAX_XLSX_METADATA_BYTES:
                raise ValueError("The expanded XLSX archive exceeds the size limit.")

        workbook = load_workbook(BytesIO(raw), read_only=True, data_only=False, keep_links=False)
        try:
            if not workbook.worksheets:
                raise ValueError("The XLSX file has no worksheets.")
            worksheet = workbook.worksheets[0]
            worksheet.reset_dimensions()
            return _read_table(iter(worksheet.values), csv_format=False)
        finally:
            workbook.close()
    except (BadZipFile, DefusedXmlException, IndexError, InvalidFileException, KeyError,
            OSError, SyntaxError, TypeError, zlib.error) as exc:
        raise ValueError("Could not read the XLSX workbook.") from exc


def _infer_csv_column(column: pd.Series) -> pd.Series:
    present = column.dropna()
    if present.empty:
        return column.astype("string")
    if present.str.fullmatch(_INTEGER).all():
        try:
            return _integer_column(column)
        except (ValueError, OverflowError):
            # Retain integers outside the supported native range as text.
            return column.astype("string")
    if present.str.fullmatch(_NUMBER).all():
        numbers = pd.to_numeric(column, errors="coerce", dtype_backend="numpy_nullable")
        nonempty_numbers = numbers[present.index]
        large_integer_part = present.str.match(r"[+-]?[0-9]{16,}(?:[.eE]|$)").any()
        underflow = present[nonempty_numbers == 0].str.contains(r"^[^eE]*[1-9]").any()
        convertible = nonempty_numbers.notna().all() and np.isfinite(nonempty_numbers).all()
        if convertible and not large_integer_part and not underflow:
            return numbers.astype("Float64")
    if present.str.fullmatch(_ISO_DATE).all():
        dates = pd.to_datetime(column, format="ISO8601", errors="coerce")
        if dates[present.index].notna().all():
            return dates
    return column.astype("string")


def _integer_column(column: pd.Series) -> pd.Series:
    values = np.fromiter((int(value) if value is not None else 0 for value in column),
                         dtype=np.int64, count=len(column))
    return pd.Series(pd.arrays.IntegerArray(values, column.isna().to_numpy()), index=column.index)


def _infer_excel_column(column: pd.Series) -> pd.Series:
    inferred = infer_dtype(column, skipna=True)
    try:
        if inferred == "integer":
            return _integer_column(column)
        if inferred == "mixed-integer-float" and any(
            isinstance(value, int) and abs(value) > 2**53 for value in column
        ):
            return column
        if inferred in {"floating", "mixed-integer-float"}:
            return column.astype("Float64")
        if inferred in {"datetime", "datetime64", "date"}:
            return pd.to_datetime(column)
    except (ValueError, OverflowError, TypeError):
        # Preserve uncommon Excel values outside pandas' native ranges.
        pass
    return column


def _column_kind(column: pd.Series) -> str:
    if is_float_dtype(column.dtype) or is_integer_dtype(column.dtype):
        return "numeric"
    if is_datetime64_any_dtype(column.dtype):
        return "datetime"
    return "categorical"


def dataset_schema(dataset: pd.DataFrame) -> list[dict]:
    """Return the ordered names and analytical kinds of the dataset's columns."""
    return [{"name": name, "kind": _column_kind(dataset[name])} for name in dataset]


def column_stats_data(dataset: pd.DataFrame, column: str) -> tuple[dict, list[str]]:
    """Return JSON-safe statistics for one column without identifying categories."""
    if column not in dataset:
        raise ValueError(f"Unknown column: {column!r}.")
    source = dataset[column]
    kind = _column_kind(source)
    valid = source.dropna()
    stats = {"column": column, "kind": kind, "count": len(valid), "missing": len(source) - len(valid)}
    notes = []

    if kind == "numeric":
        finite = valid[np.isfinite(valid)]
        stats.update(count=len(finite), non_finite=len(valid) - len(finite))
        stats.update(_numeric_summary(finite))
        if stats["non_finite"]:
            notes.append("Non-finite numbers are excluded from numeric statistics.")
        if len(finite) > 1 and any(stats[key] is None for key in ("mean", "median", "std")):
            notes.append("A numeric statistic exceeded the supported floating-point range.")
    elif kind == "datetime":
        stats.update(min=valid.min().isoformat() if len(valid) else None,
                     max=valid.max().isoformat() if len(valid) else None)
    else:
        stats["unique_count"] = int(valid.nunique())
    return stats, notes


def _numeric_summary(finite: pd.Series) -> dict:
    count = len(finite)
    if not count:
        return dict.fromkeys(("min", "max", "mean", "median", "std"))

    minimum, maximum = _finite_number(finite.min()), _finite_number(finite.max())
    stats = {"min": minimum, "max": maximum}
    magnitude = max(abs(minimum), abs(maximum))
    integer = is_integer_dtype(finite.dtype)
    # Pandas' integer reductions can lose exact totals or differences at this scale.
    if integer and magnitude * count > 2**53:
        stats.update(_precise_statistics(finite))
        return stats

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        average = _finite_number(finite.mean())
        middle = _finite_number(finite.median())
        deviation = _finite_number(finite.std()) if count > 1 else None
    spread = maximum - minimum
    if average is None or middle is None or (count > 1 and deviation is None) or (
        spread > 0 and (spread <= magnitude * math.sqrt(np.finfo(float).eps)
                        or deviation < math.sqrt(np.finfo(float).tiny))
    ):
        stats.update(_precise_statistics(finite))
        return stats

    if not integer and minimum < 0 < maximum:
        # Compensate for cancellation while preserving ordinary reduction output.
        try:
            compensated = math.fsum(finite) / count
        except OverflowError:
            compensated = mean(finite.tolist())
        if (average == 0) != (compensated == 0) or abs(average - compensated) > 2 * math.ulp(compensated):
            average = compensated
    stats.update(mean=average, median=middle, std=deviation)
    return stats


def _precise_statistics(finite: pd.Series) -> dict:
    # Compute with exact integer ratios before rounding to the output number type.
    values = sorted(finite.tolist())
    pivot = len(values) // 2
    middle = values[pivot] if len(values) % 2 else mean(values[pivot - 1:pivot + 1])
    try:
        deviation = _finite_number(stdev(values)) if len(values) > 1 else None
    except OverflowError:
        deviation = None
    return {"mean": mean(values), "median": middle, "std": deviation}


def _finite_number(value):
    if value is pd.NA:
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return float(value) if math.isfinite(value) else None


def profile_data(dataset: pd.DataFrame) -> tuple[dict, list[str]]:
    """Summarize the table without including previews or categorical values."""
    summaries = []
    notes = []
    for name in dataset:
        stats, column_notes = column_stats_data(dataset, name)
        stats["name"] = stats.pop("column")
        summaries.append(stats)
        notes.extend(note for note in column_notes if note not in notes)
    profile = {
        "rows": len(dataset),
        "columns": len(dataset.columns),
        "duplicate_rows": int(dataset.duplicated().sum()),
        "missing_cells": sum(column["missing"] for column in summaries),
        "column_summary": summaries,
    }
    return profile, notes
