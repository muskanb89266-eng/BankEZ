"""Tests for preprocessing quality checks, duplicate removal, and identifier/protected exclusions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from modules.data_preprocessing import (
    compute_categorical_summary,
    compute_column_profile,
    compute_numeric_summary,
    remove_exact_duplicates,
)
from utils.security import detect_identifier_columns, detect_protected_columns, get_default_excluded_predictors


def test_column_profiling_and_missingness_summary():
    df = pd.DataFrame(
        {
            "transaction_id": ["T1", "T2", "T3", "T4"],
            "gender": ["F", "M", "F", "M"],
            "transaction_amount": [100.0, np.nan, 300.0, 400.0],
            "merchant_category": ["Retail", "Travel", np.nan, "Retail"],
            "constant_col": ["SAME", "SAME", "SAME", "SAME"],
            "is_fraud": [0, 1, 0, 0],
        }
    )

    profile = compute_column_profile(df)
    role_map = dict(zip(profile["column"], profile["role"]))
    assert role_map["transaction_id"] == "Identifier (Excluded)"
    assert role_map["gender"] == "Protected Attribute (Excluded)"
    assert role_map["is_fraud"] == "Target (Outcome)"
    assert role_map["transaction_amount"] == "Numeric Predictor"

    const_map = dict(zip(profile["column"], profile["is_constant"]))
    assert const_map["constant_col"] is True

    num_sum = compute_numeric_summary(df)
    assert "transaction_amount" in num_sum["column"].values
    cat_sum = compute_categorical_summary(df)
    assert "merchant_category" in cat_sum["column"].values


def test_identifier_and_protected_attribute_exclusion():
    df = pd.DataFrame(
        {
            "customer_id": [f"C{i}" for i in range(30)],
            "email": [f"user{i}@example.com" for i in range(30)],
            "ethnicity": ["GroupA", "GroupB"] * 15,
            "religion": ["R1", "R2"] * 15,
            "caste": ["C1", "C2"] * 15,
            "credit_score": [700] * 30,
            "is_fraud": [0, 1] * 15,
        }
    )

    ids = detect_identifier_columns(df, exclude_cols=("is_fraud",))
    prot = detect_protected_columns(df)
    excl = get_default_excluded_predictors(df)

    assert "customer_id" in ids
    assert "email" in ids
    assert "ethnicity" in prot
    assert "religion" in prot
    assert "caste" in prot
    assert "credit_score" not in excl
    assert "is_fraud" in excl


def test_duplicate_removal_preserves_clean_rows():
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    dedup, removed = remove_exact_duplicates(df)
    assert removed == 1
    assert len(dedup) == 2
