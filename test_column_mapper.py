"""Tests for flexible column mapping, alias matching, and uncertain-match safety."""

from __future__ import annotations

import pandas as pd
import pytest

from utils.column_mapper import (
    NOT_USED_OPTION,
    apply_column_mapping,
    mapping_signature,
    suggest_column_mappings,
    validate_mapping_selection,
)


def test_alias_recognition_and_canonical_mapping():
    df = pd.DataFrame(
        {
            "txn_id": ["T1", "T2", "T3"],
            "cust_id": ["C1", "C2", "C3"],
            "txn_amount": [100.0, 250.5, 42.0],
            "txn_date": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "age_years": [30, 45, 52],
            "yearly_income": [55000, 82000, 91000],
            "cibil_score": [710, 650, 780],
            "principal_amount": [10000, 15000, 5000],
            "fraud_flag": [0, 1, 0],
            "default_label": ["No", "Yes", "No"],
            "branch_region": ["North", "South", "East"],
        }
    )

    suggestions = suggest_column_mappings(df)
    by_field = {s["canonical_field"]: s for s in suggestions}

    assert by_field["transaction_amount"]["suggested_column"] == "txn_amount"
    assert by_field["transaction_amount"]["match_status"] == "Alias Match"
    assert by_field["credit_score"]["suggested_column"] == "cibil_score"
    assert by_field["loan_amount"]["suggested_column"] == "principal_amount"
    assert by_field["is_fraud"]["suggested_column"] == "fraud_flag"
    assert by_field["loan_default"]["suggested_column"] == "default_label"

    confirmed = {s["canonical_field"]: s["suggested_column"] for s in suggestions}
    mapped_df, report = apply_column_mapping(df, confirmed, keep_unmapped=True)

    assert "transaction_amount" in mapped_df.columns
    assert "credit_score" in mapped_df.columns
    assert "is_fraud" in mapped_df.columns
    assert "loan_default" in mapped_df.columns
    assert "branch_region" in mapped_df.columns
    assert "branch_region" in report["retained_extra_columns"]


def test_uncertain_or_incompatible_columns_are_not_silently_accepted():
    # Unrelated numeric column and incompatible string column named 'amount'
    df = pd.DataFrame(
        {
            "metric_1": [10.0, 20.0, 30.0],
            "random_score_xyz": [500, 600, 700],
            "amount": ["high", "low", "medium"],  # Incompatible string values for numeric transaction_amount
        }
    )
    suggestions = suggest_column_mappings(df)
    by_field = {s["canonical_field"]: s for s in suggestions}

    assert by_field["transaction_amount"]["suggested_column"] == NOT_USED_OPTION
    assert by_field["transaction_amount"]["match_status"] == "Uncertain / Needs Confirmation"
    assert by_field["credit_score"]["suggested_column"] == NOT_USED_OPTION
    assert by_field["annual_income"]["suggested_column"] == NOT_USED_OPTION


def test_duplicate_source_mapping_rejected_and_signature_changes():
    bad_map = {"transaction_amount": "col_a", "annual_income": "col_a"}
    errors = validate_mapping_selection(bad_map)
    assert len(errors) == 1

    sig1 = mapping_signature({"transaction_amount": "col_a"}, keep_unmapped=True)
    sig2 = mapping_signature({"transaction_amount": "col_b"}, keep_unmapped=True)
    sig3 = mapping_signature({"transaction_amount": "col_a"}, keep_unmapped=False)
    assert sig1 != sig2
    assert sig1 != sig3
