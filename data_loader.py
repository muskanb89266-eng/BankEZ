"""Dataset loading, column name cleaning, and multi-sheet Excel support."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import pandas as pd

from utils.security import get_safe_logger

logger = get_safe_logger(__name__)

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")


class DataLoadError(Exception):
    """Raised when an uploaded or sample dataset cannot be loaded cleanly."""


def clean_column_names(columns: IterableLike) -> tuple[list[str], dict[str, str]]:
    """
    Clean raw column names into normalized snake_case identifiers while preserving uniqueness.

    Returns (cleaned_columns, original_to_cleaned_map).
    """
    cleaned_list: list[str] = []
    seen: dict[str, int] = {}
    rename_map: dict[str, str] = {}

    for idx, raw_col in enumerate(columns):
        raw_str = "" if raw_col is None else str(raw_col).strip()
        if not raw_str or raw_str.lower().startswith("unnamed:"):
            base = f"column_{idx + 1}"
        else:
            base = re.sub(r"[^a-zA-Z0-9]+", "_", raw_str.lower()).strip("_")
            if not base:
                base = f"column_{idx + 1}"
            elif base[0].isdigit():
                base = f"col_{base}"

        if base in seen:
            seen[base] += 1
            unique_name = f"{base}_{seen[base]}"
        else:
            seen[base] = 0
            unique_name = base

        cleaned_list.append(unique_name)
        rename_map[raw_str if raw_str else f"col_{idx}"] = unique_name

    return cleaned_list, rename_map


IterableLike = Any


def _get_extension(filename: str) -> str:
    return Path(filename).suffix.lower()


def _to_bytes_buffer(file_source: bytes | io.BytesIO | str | Path) -> io.BytesIO:
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise DataLoadError(f"File not found: {path.name}")
        data = path.read_bytes()
        if not data:
            raise DataLoadError(f"The file '{path.name}' is empty.")
        return io.BytesIO(data)
    if isinstance(file_source, bytes):
        if not file_source:
            raise DataLoadError("The uploaded file is empty (0 bytes).")
        return io.BytesIO(file_source)
    if hasattr(file_source, "getvalue"):
        data = file_source.getvalue()
        if not data:
            raise DataLoadError("The uploaded file is empty (0 bytes).")
        return io.BytesIO(data)
    if hasattr(file_source, "read"):
        pos = file_source.tell() if hasattr(file_source, "tell") else None
        data = file_source.read()
        if pos is not None and hasattr(file_source, "seek"):
            file_source.seek(pos)
        if not data:
            raise DataLoadError("The uploaded file is empty (0 bytes).")
        return io.BytesIO(data)
    raise DataLoadError("Unsupported file input source.")


def _validate_dataframe(df: pd.DataFrame, source_label: str) -> pd.DataFrame:
    if df is None or df.empty or len(df.columns) == 0:
        raise DataLoadError(f"{source_label} contains no rows or columns.")

    # Drop completely empty rows and completely empty unnamed columns if Excel had trailing blanks
    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        raise DataLoadError(f"{source_label} contains only blank rows.")

    cleaned_cols, _ = clean_column_names(df.columns)
    df = df.copy()
    df.columns = cleaned_cols
    return df


def load_csv(file_source: bytes | io.BytesIO | str | Path, filename: str = "dataset.csv") -> pd.DataFrame:
    """Load a CSV file with fallback encodings and column name cleaning."""
    buf = _to_bytes_buffer(file_source)
    last_error: Exception | None = None

    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
        buf.seek(0)
        try:
            df = pd.read_csv(buf, encoding=encoding)
            validated = _validate_dataframe(df, f"CSV file '{filename}'")
            logger.info("Loaded CSV '%s' with shape %s", filename, validated.shape)
            return validated
        except pd.errors.EmptyDataError as exc:
            raise DataLoadError(f"CSV file '{filename}' is empty or has no readable columns.") from exc
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except DataLoadError:
            raise
        except Exception as exc:
            raise DataLoadError(f"Could not parse CSV file '{filename}': {exc}") from exc

    raise DataLoadError(f"Unable to decode CSV file '{filename}': {last_error}")


def get_excel_sheet_names(file_source: bytes | io.BytesIO | str | Path, filename: str) -> list[str]:
    """Detect and return all worksheet names in an XLSX or XLS workbook."""
    ext = _get_extension(filename)
    if ext not in (".xlsx", ".xls"):
        raise DataLoadError(f"Unsupported Excel extension '{ext}'. Expected .xlsx or .xls.")

    buf = _to_bytes_buffer(file_source)
    engine = "openpyxl" if ext == ".xlsx" else "xlrd"

    try:
        excel_file = pd.ExcelFile(buf, engine=engine)
        sheets = list(excel_file.sheet_names)
        if not sheets:
            raise DataLoadError(f"Workbook '{filename}' contains no worksheets.")
        logger.info("Detected %d worksheet(s) in '%s'", len(sheets), filename)
        return sheets
    except DataLoadError:
        raise
    except ImportError as exc:
        raise DataLoadError(
            f"Required Excel engine '{engine}' for '{ext}' files is not available: {exc}"
        ) from exc
    except Exception as exc:
        raise DataLoadError(f"Could not read Excel workbook '{filename}': {exc}") from exc


def load_excel_sheet(
    file_source: bytes | io.BytesIO | str | Path,
    sheet_name: str,
    filename: str = "workbook.xlsx",
) -> pd.DataFrame:
    """Load ONLY the specified worksheet from an Excel workbook."""
    ext = _get_extension(filename)
    if ext not in (".xlsx", ".xls"):
        raise DataLoadError(f"Unsupported Excel extension '{ext}'. Expected .xlsx or .xls.")

    available_sheets = get_excel_sheet_names(file_source, filename)
    if sheet_name not in available_sheets:
        raise DataLoadError(
            f"Worksheet '{sheet_name}' was not found in '{filename}'. "
            f"Available worksheets: {', '.join(available_sheets)}"
        )

    buf = _to_bytes_buffer(file_source)
    engine = "openpyxl" if ext == ".xlsx" else "xlrd"

    try:
        df = pd.read_excel(buf, sheet_name=sheet_name, engine=engine)
        validated = _validate_dataframe(df, f"Worksheet '{sheet_name}' in '{filename}'")
        logger.info("Loaded worksheet '%s' from '%s' with shape %s", sheet_name, filename, validated.shape)
        return validated
    except DataLoadError:
        raise
    except Exception as exc:
        raise DataLoadError(
            f"Could not read worksheet '{sheet_name}' from '{filename}': {exc}"
        ) from exc


def load_dataset_file(
    file_source: bytes | io.BytesIO | str | Path,
    filename: str,
    sheet_name: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Unified loader for CSV, XLSX, and XLS files.

    Returns (dataframe, metadata_dict).
    """
    ext = _get_extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        raise DataLoadError(
            f"Unsupported file format '{ext}'. Supported formats: CSV, XLSX, XLS."
        )

    if ext == ".csv":
        df = load_csv(file_source, filename=filename)
        meta = {
            "file_name": filename,
            "file_type": "CSV",
            "sheet_names": [],
            "selected_sheet": None,
            "row_count": int(len(df)),
            "col_count": int(len(df.columns)),
        }
        return df, meta

    sheets = get_excel_sheet_names(file_source, filename=filename)
    chosen_sheet = sheet_name if sheet_name is not None else sheets[0]
    df = load_excel_sheet(file_source, sheet_name=chosen_sheet, filename=filename)
    meta = {
        "file_name": filename,
        "file_type": ext.lstrip(".").upper(),
        "sheet_names": sheets,
        "selected_sheet": chosen_sheet,
        "row_count": int(len(df)),
        "col_count": int(len(df.columns)),
    }
    return df, meta
