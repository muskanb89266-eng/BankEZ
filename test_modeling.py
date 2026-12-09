"""Tests for supervised Fraud/Default training, target normalization, anomaly screening, and Scenarios A-G."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from utils.column_mapper import apply_column_mapping, suggest_column_mappings
from utils.data_loader import load_csv, load_excel_sheet
from utils.modeling import (
    MODEL_NAMES,
    TargetValidationError,
    compute_threshold_curve,
    compute_threshold_metrics,
    normalize_binary_target,
    run_anomaly_screening,
    train_supervised_models,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.mark.parametrize(
    "raw_vals,expected",
    [
        ([0, 1, 0, 1], [0, 1, 0, 1]),
        (["No", "Yes", "no", "YES"], [0, 1, 0, 1]),
        ([False, True, False, True], [0, 1, 0, 1]),
        (["Legitimate", "Fraud", "legit", "fraudulent"], [0, 1, 0, 1]),
        (["Paid", "Default", "Current", "Defaulted"], [0, 1, 0, 1]),
    ],
)
def test_target_normalization_variants(raw_vals, expected):
    s = pd.Series(raw_vals)
    norm, info = normalize_binary_target(s, target_name="test_target")
    assert norm.astype(int).tolist() == expected
    assert info["class_0_count"] == 2
    assert info["class_1_count"] == 2


def test_scenario_a_both_targets_train_independently():
    df = load_csv(DATA_DIR / "sample_banking_data.csv", filename="sample_banking_data.csv")

    fraud_res = train_supervised_models(df, target_col="is_fraud", test_size=0.25)
    default_res = train_supervised_models(df, target_col="loan_default", test_size=0.25)

    for res in (fraud_res, default_res):
        assert set(res["models"].keys()) == set(MODEL_NAMES)
        assert "is_fraud" not in res["predictor_cols"]
        assert "loan_default" not in res["predictor_cols"]
        assert "transaction_id" not in res["predictor_cols"]
        assert "customer_id" not in res["predictor_cols"]
        for m_name, m_data in res["models"].items():
            for metric in ("Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "PR-AUC"):
                val = m_data["metrics"][metric]
                assert 0.0 <= val <= 1.0
            cm = m_data["confusion_matrix"]
            assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == res["test_rows"]


def test_scenario_b_fraud_only_and_scenario_c_default_only():
    xlsx_path = DATA_DIR / "sample_banking_workbook.xlsx"

    # Scenario B: Fraud target only
    raw_fraud = load_excel_sheet(xlsx_path, sheet_name="Transactions_Fraud", filename=xlsx_path.name)
    sugg_f = {s["canonical_field"]: s["suggested_column"] for s in suggest_column_mappings(raw_fraud)}
    mapped_fraud, _ = apply_column_mapping(raw_fraud, sugg_f, keep_unmapped=True)

    fraud_res = train_supervised_models(mapped_fraud, target_col="is_fraud", test_size=0.2)
    assert len(fraud_res["models"]) == 3
    with pytest.raises(TargetValidationError):
        train_supervised_models(mapped_fraud, target_col="loan_default", test_size=0.2)

    # Scenario C: Default target only
    raw_def = load_excel_sheet(xlsx_path, sheet_name="Loan_Portfolios", filename=xlsx_path.name)
    sugg_d = {s["canonical_field"]: s["suggested_column"] for s in suggest_column_mappings(raw_def)}
    mapped_def, _ = apply_column_mapping(raw_def, sugg_d, keep_unmapped=True)

    default_res = train_supervised_models(mapped_def, target_col="loan_default", test_size=0.2)
    assert len(default_res["models"]) == 3
    with pytest.raises(TargetValidationError):
        train_supervised_models(mapped_def, target_col="is_fraud", test_size=0.2)


def test_scenario_d_neither_target_anomaly_screening_works():
    xlsx_path = DATA_DIR / "sample_banking_workbook.xlsx"
    raw_unlabelled = load_excel_sheet(xlsx_path, sheet_name="Unlabelled_Screening", filename=xlsx_path.name)

    with pytest.raises(TargetValidationError):
        train_supervised_models(raw_unlabelled, target_col="is_fraud")
    with pytest.raises(TargetValidationError):
        train_supervised_models(raw_unlabelled, target_col="loan_default")

    anom_res = run_anomaly_screening(raw_unlabelled, contamination=0.05, n_estimators=100)
    assert anom_res["total_records"] == len(raw_unlabelled)
    assert anom_res["anomaly_count"] > 0
    assert "anomaly_flag" in anom_res["results_df"].columns
    assert "anomaly_score" in anom_res["results_df"].columns


def test_scenario_f_missing_values_unexpected_categories_and_mixed_types():
    rng = np.random.default_rng(7)
    n = 120
    df = pd.DataFrame(
        {
            "transaction_id": [f"ID_{i}" for i in range(n)],
            "transaction_amount": [np.nan if i % 7 == 0 else float(rng.uniform(20, 5000)) for i in range(n)],
            "merchant_category": [
                np.nan if i % 9 == 0 else f"Cat_{i % 4}" if i < 90 else f"UnseenCat_{i % 6}"
                for i in range(n)
            ],
            "mixed_col": [10 if i % 3 == 0 else "text_val" for i in range(n)],
            "constant_col": ["X"] * n,
            "all_nan_col": [np.nan] * n,
            "gender": ["F" if i % 2 == 0 else "M" for i in range(n)],
            "is_fraud": ["Fraud" if i % 5 == 0 else "Legitimate" for i in range(n)],
        }
    )

    res = train_supervised_models(df, target_col="is_fraud", test_size=0.25)
    assert "constant_col" in res["dropped_in_fit"]
    assert "all_nan_col" in res["dropped_in_fit"]
    assert "gender" not in res["predictor_cols"]
    assert len(res["models"]) == 3


def test_scenario_g_insufficient_class_observations():
    df_single = pd.DataFrame(
        {
            "transaction_amount": [100, 200, 300, 400, 500],
            "is_fraud": [0, 0, 0, 0, 0],
        }
    )
    with pytest.raises(TargetValidationError, match="only one class"):
        train_supervised_models(df_single, target_col="is_fraud")

    df_tiny = pd.DataFrame(
        {
            "transaction_amount": [100, 200, 300, 400, 500, 600],
            "is_fraud": [0, 0, 0, 0, 0, 1],
        }
    )
    with pytest.raises(TargetValidationError):
        train_supervised_models(df_tiny, target_col="is_fraud", test_size=0.25)


def test_threshold_metrics_and_curve():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.4, 0.6, 0.7, 0.9])

    m_low = compute_threshold_metrics(y_true, y_prob, threshold=0.35)
    m_high = compute_threshold_metrics(y_true, y_prob, threshold=0.65)
    assert m_low["recall"] >= m_high["recall"]
    assert m_high["precision"] >= m_low["precision"]

    curve = compute_threshold_curve(y_true, y_prob)
    assert not curve.empty
    assert {"threshold", "Precision", "Recall", "F1 Score"}.issubset(curve.columns)
