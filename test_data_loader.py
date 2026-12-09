"""Tests for CSV loading, Excel multi-worksheet loading, column name cleaning, and invalid files."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

from utils.data_loader import (
    DataLoadError,
    clean_column_names,
    get_excel_sheet_names,
    load_csv,
    load_dataset_file,
    load_excel_sheet,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_clean_column_names_handles_spaces_duplicates_and_unnamed():
    raw_cols = [" Transaction Amount ", "Transaction  Amount", "Unnamed: 0", "123_code", "Customer-Age!"]
    cleaned, _ = clean_column_names(raw_cols)
    assert cleaned[0] == "transaction_amount"
    assert cleaned[1] == "transaction_amount_1"
    assert cleaned[2] == "column_3"
    assert cleaned[3] == "col_123_code"
    assert cleaned[4] == "customer_age"
    assert len(set(cleaned)) == len(cleaned)


def test_load_sample_csv():
    csv_path = DATA_DIR / "sample_banking_data.csv"
    df, meta = load_dataset_file(csv_path, filename=csv_path.name)
    assert meta["file_type"] == "CSV"
    assert meta["selected_sheet"] is None
    assert len(df) == 1500
    assert "is_fraud" in df.columns
    assert "loan_default" in df.columns


def test_scenario_e_multi_worksheet_excel_loads_only_selected_sheet():
    xlsx_path = DATA_DIR / "sample_banking_workbook.xlsx"
    sheets = get_excel_sheet_names(xlsx_path, filename=xlsx_path.name)
    assert len(sheets) == 4
    assert "Transactions_Fraud" in sheets
    assert "Loan_Portfolios" in sheets
    assert "Unlabelled_Screening" in sheets

    df_fraud = load_excel_sheet(xlsx_path, sheet_name="Transactions_Fraud", filename=xlsx_path.name)
    df_default = load_excel_sheet(xlsx_path, sheet_name="Loan_Portfolios", filename=xlsx_path.name)

    assert len(df_fraud) == 500
    assert "fraud_flag" in df_fraud.columns
    assert "default_label" not in df_fraud.columns

    assert len(df_default) == 500
    assert "default_label" in df_default.columns
    assert "fraud_flag" not in df_default.columns


def test_invalid_dataset_handling():
    with pytest.raises(DataLoadError):
        load_csv(b"", filename="empty.csv")

    with pytest.raises(DataLoadError):
        load_csv(b"   \n  \n", filename="blank.csv")

    with pytest.raises(DataLoadError):
        load_dataset_file(b"abc", filename="unsupported.json")

    with pytest.raises(DataLoadError):
        get_excel_sheet_names(b"not_an_excel_file", filename="corrupt.xlsx")


def test_empty_excel_worksheet_raises_clear_error():
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame({"a": [1, 2]}).to_excel(writer, sheet_name="ValidSheet", index=False)
        pd.DataFrame().to_excel(writer, sheet_name="EmptySheet", index=False)
    buf.seek(0)

    sheets = get_excel_sheet_names(buf.getvalue(), filename="mixed.xlsx")
    assert sheets == ["ValidSheet", "EmptySheet"]

    with pytest.raises(DataLoadError, match="EmptySheet"):
        load_excel_sheet(buf.getvalue(), sheet_name="EmptySheet", filename="mixed.xlsx")
