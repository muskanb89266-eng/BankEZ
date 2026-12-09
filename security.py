"""Privacy, identifier detection, protected attribute screening, and safe logging."""

from __future__ import annotations

import logging
import re
from typing import Iterable

import pandas as pd

# Canonical and common identifier patterns (excluded from model predictors by default)
IDENTIFIER_NAME_PATTERNS = (
    r"^id$",
    r"(^|_)id$",
    r"^uuid$",
    r"^guid$",
    r"transaction_id",
    r"txn_id",
    r"trans_id",
    r"customer_id",
    r"cust_id",
    r"client_id",
    r"user_id",
    r"borrower_id",
    r"account_id",
    r"acct_id",
    r"acc_id",
    r"account_no",
    r"account_number",
    r"card_number",
    r"iban",
    r"ssn",
    r"sin",
    r"pan_number",
    r"tax_id",
    r"national_id",
    r"passport",
    r"email",
    r"phone",
    r"mobile",
    r"full_name",
    r"customer_name",
    r"first_name",
    r"last_name",
    r"address",
    r"ip_address",
)

# Protected characteristic patterns (excluded from model predictors by default)
PROTECTED_ATTRIBUTE_PATTERNS = (
    r"\bgender\b",
    r"\bsex\b",
    r"\breligion\b",
    r"\bcaste\b",
    r"\brace\b",
    r"\bethnicity\b",
    r"\bethnic\b",
    r"\bnationality\b",
    r"\bmarital_status\b",
    r"\bsexual_orientation\b",
    r"\bdisability\b",
    r"\bpregnant\b",
    r"\bpregnancy\b",
    r"\bpolitical\b",
)

# Non-predictive metadata/origin columns
METADATA_COLUMNS = {"dataset_origin", "record_source"}


def get_safe_logger(name: str = "bankshield") -> logging.Logger:
    """Return a logger configured without exposing raw customer rows."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter("[%(levelname)s] %(name)s: %(message)s")
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger


def _matches_any(col_name: str, patterns: Iterable[str]) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(col_name).strip().lower()).strip("_")
    for pattern in patterns:
        if re.search(pattern, normalized):
            return True
    return False


def detect_identifier_columns(df: pd.DataFrame, exclude_cols: Iterable[str] = ()) -> dict[str, str]:
    """
    Detect potential identifier columns and return {col_name: reason}.

    Checks both column name patterns and high-cardinality string uniqueness.
    """
    skip = set(exclude_cols)
    detected: dict[str, str] = {}
    n_rows = len(df)

    for col in df.columns:
        if col in skip:
            continue
        col_str = str(col)
        if col_str in METADATA_COLUMNS:
            detected[col_str] = "Dataset provenance metadata column"
            continue
        if _matches_any(col_str, IDENTIFIER_NAME_PATTERNS):
            detected[col_str] = "Column name matches identifier / PII pattern"
            continue

        # High-cardinality string uniqueness heuristic (avoid flagging dates or continuous floats)
        series = df[col]
        if n_rows >= 20 and (pd.api.types.is_string_dtype(series) or series.dtype == object):
            non_null = series.dropna()
            if len(non_null) >= 20:
                unique_ratio = non_null.nunique() / len(non_null)
                if unique_ratio >= 0.95:
                    # Ensure it's not a date-like column with high uniqueness
                    sample = non_null.astype(str).head(25)
                    parsed_dates = pd.to_datetime(sample, errors="coerce", format="mixed")
                    if parsed_dates.notna().mean() < 0.8:
                        detected[col_str] = f"High-cardinality string ({unique_ratio:.0%} unique values)"

    return detected


def detect_protected_columns(df: pd.DataFrame) -> dict[str, str]:
    """Detect protected characteristic columns and return {col_name: reason}."""
    detected: dict[str, str] = {}
    for col in df.columns:
        col_str = str(col)
        if _matches_any(col_str, PROTECTED_ATTRIBUTE_PATTERNS):
            detected[col_str] = "Protected demographic characteristic (excluded by default)"
    return detected


def get_default_excluded_predictors(
    df: pd.DataFrame,
    target_cols: Iterable[str] = ("is_fraud", "loan_default"),
) -> dict[str, str]:
    """Return all columns excluded from model predictors by default with reasons."""
    excluded: dict[str, str] = {}
    target_set = set(target_cols)
    for t in target_set:
        if t in df.columns:
            excluded[t] = "Target outcome column"

    for col, reason in detect_identifier_columns(df, exclude_cols=target_set).items():
        excluded[col] = reason

    for col, reason in detect_protected_columns(df).items():
        excluded[col] = reason

    return excluded
