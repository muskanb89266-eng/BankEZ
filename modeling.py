"""Leakage-free Scikit-learn modeling, evaluation, and anomaly screening engine."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from utils.security import get_default_excluded_predictors, get_safe_logger

logger = get_safe_logger(__name__)

POSITIVE_LABELS = {
    "1",
    "1.0",
    "true",
    "yes",
    "y",
    "fraud",
    "fraudulent",
    "default",
    "defaulted",
    "bad",
    "positive",
    "high_risk",
}
NEGATIVE_LABELS = {
    "0",
    "0.0",
    "false",
    "no",
    "n",
    "legitimate",
    "legit",
    "not_fraud",
    "non_fraud",
    "normal",
    "no_default",
    "non_default",
    "paid",
    "current",
    "good",
    "negative",
    "low_risk",
}

MODEL_NAMES = ("Logistic Regression", "Decision Tree", "Random Forest")


class TargetValidationError(Exception):
    """Raised when a target variable is missing, non-binary, or lacks enough class observations."""


class ModelingError(Exception):
    """Raised when training or screening cannot proceed on the provided features."""


def normalize_binary_target(series: pd.Series, target_name: str = "target") -> tuple[pd.Series, dict[str, Any]]:
    """
    Normalize common binary target encodings into 0/1 integers.

    Supported formats: 0/1, Yes/No, True/False, Fraud/Legitimate, Default/Paid, etc.
    Missing values are preserved as NaN so callers can drop only missing-target rows.
    """
    if series is None or len(series) == 0:
        raise TargetValidationError(f"Target column '{target_name}' is empty.")

    normalized = pd.Series(np.nan, index=series.index, dtype="float64")
    unrecognized: set[str] = set()

    for idx, val in series.items():
        if pd.isna(val):
            continue
        if isinstance(val, (bool, np.bool_)):
            normalized.at[idx] = 1.0 if val else 0.0
            continue
        if isinstance(val, (int, float, np.integer, np.floating)):
            if np.isnan(val):
                continue
            if val in (0, 0.0):
                normalized.at[idx] = 0.0
                continue
            if val in (1, 1.0):
                normalized.at[idx] = 1.0
                continue

        token = str(val).strip().lower().replace("-", "_").replace(" ", "_")
        if token in POSITIVE_LABELS:
            normalized.at[idx] = 1.0
        elif token in NEGATIVE_LABELS:
            normalized.at[idx] = 0.0
        else:
            unrecognized.add(str(val))

    if unrecognized:
        sample_bad = ", ".join(sorted(unrecognized)[:5])
        raise TargetValidationError(
            f"Target column '{target_name}' contains unrecognized class labels ({sample_bad}). "
            "Supported binary values include 0/1, Yes/No, True/False, Fraud/Legitimate, or Default/Paid."
        )

    valid = normalized.dropna().astype(int)
    if valid.empty:
        raise TargetValidationError(f"Target column '{target_name}' has no non-missing observations.")

    counts = valid.value_counts().to_dict()
    if len(counts) < 2:
        only_cls = next(iter(counts.keys()))
        raise TargetValidationError(
            f"Target column '{target_name}' contains only one class ({only_cls}) across {len(valid)} rows. "
            "Supervised classification requires labelled examples from both classes (0 and 1)."
        )

    min_class_count = min(counts.values())
    if min_class_count < 2:
        raise TargetValidationError(
            f"Target column '{target_name}' has only {min_class_count} observation in the minority class. "
            "At least 2 observations per class (and ideally 10+) are required for stratified train/test splitting."
        )

    info = {
        "total_rows": int(len(series)),
        "valid_rows": int(len(valid)),
        "missing_target_rows": int(len(series) - len(valid)),
        "class_0_count": int(counts.get(0, 0)),
        "class_1_count": int(counts.get(1, 0)),
        "positive_rate": float(valid.mean()),
    }
    return normalized, info


def _is_date_like_series(series: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    non_null = series.dropna()
    if non_null.empty:
        return False
    sample = non_null.astype(str).head(40)
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return float(parsed.notna().mean()) >= 0.8


class FeatureSanitizer(BaseEstimator, TransformerMixin):
    """
    Fit-safe feature sanitizer that parses dates, handles mixed types,
    and drops columns that are constant or all-NaN in the training split.
    """

    def __init__(self, max_categorical_cardinality: int = 50):
        self.max_categorical_cardinality = max_categorical_cardinality

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeatureSanitizer":
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        self.date_cols_: list[str] = []
        self.numeric_cols_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.dropped_cols_: dict[str, str] = {}

        for col in X_df.columns:
            col_str = str(col)
            s = X_df[col]
            non_null = s.dropna()
            if non_null.empty:
                self.dropped_cols_[col_str] = "All missing values in training data"
                continue
            if non_null.astype(str).nunique() <= 1:
                self.dropped_cols_[col_str] = "Constant column in training data"
                continue

            if _is_date_like_series(s):
                self.date_cols_.append(col_str)
                continue

            if pd.api.types.is_bool_dtype(s):
                self.numeric_cols_.append(col_str)
                continue

            if pd.api.types.is_numeric_dtype(s):
                self.numeric_cols_.append(col_str)
                continue

            # Mixed numeric-string check
            coerced = pd.to_numeric(non_null.astype(str).str.replace(",", "", regex=False), errors="coerce")
            if float(coerced.notna().mean()) >= 0.85:
                self.numeric_cols_.append(col_str)
            else:
                n_unique = non_null.astype(str).nunique()
                if n_unique > self.max_categorical_cardinality and len(non_null) > 0:
                    # Still allow top categories or retain if reasonable; drop extreme free-text IDs
                    if n_unique / max(len(non_null), 1) > 0.8 and n_unique > 100:
                        self.dropped_cols_[col_str] = f"High-cardinality text ({n_unique} unique values)"
                        continue
                self.categorical_cols_.append(col_str)

        # Output column tracking
        self.output_numeric_cols_: list[str] = list(self.numeric_cols_)
        for dcol in self.date_cols_:
            self.output_numeric_cols_.extend([f"{dcol}_month", f"{dcol}_dayofweek"])
        self.output_categorical_cols_: list[str] = list(self.categorical_cols_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        out: dict[str, pd.Series] = {}

        for col in self.numeric_cols_:
            if col in X_df.columns:
                if pd.api.types.is_bool_dtype(X_df[col]):
                    vals = X_df[col].astype(float)
                else:
                    vals = pd.to_numeric(
                        X_df[col].astype(str).str.replace(",", "", regex=False)
                        if X_df[col].dtype == object or pd.api.types.is_string_dtype(X_df[col])
                        else X_df[col],
                        errors="coerce",
                    )
                vals = vals.replace([np.inf, -np.inf], np.nan).astype(float)
            else:
                vals = pd.Series(np.nan, index=X_df.index, dtype=float)
            out[col] = vals

        for dcol in self.date_cols_:
            if dcol in X_df.columns:
                parsed = pd.to_datetime(X_df[dcol], errors="coerce", format="mixed")
                out[f"{dcol}_month"] = parsed.dt.month.astype(float)
                out[f"{dcol}_dayofweek"] = parsed.dt.day_of_week.astype(float)
            else:
                out[f"{dcol}_month"] = pd.Series(np.nan, index=X_df.index, dtype=float)
                out[f"{dcol}_dayofweek"] = pd.Series(np.nan, index=X_df.index, dtype=float)

        for col in self.categorical_cols_:
            if col in X_df.columns:
                s = X_df[col]
                clean_s = s.where(s.notna(), np.nan)
                clean_s = clean_s.map(lambda v: np.nan if pd.isna(v) else str(v).strip())
                out[col] = clean_s.astype(object)
            else:
                out[col] = pd.Series(np.nan, index=X_df.index, dtype=object)

        return pd.DataFrame(out, index=X_df.index)


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    scaler_type: str = "standard",
) -> ColumnTransformer:
    """Create a leakage-free ColumnTransformer for numeric and categorical predictors."""
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scaler_type == "standard":
        num_steps.append(("scaler", StandardScaler()))
    elif scaler_type == "robust":
        num_steps.append(("scaler", RobustScaler()))

    cat_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    transformers = []
    if numeric_cols:
        transformers.append(("num", Pipeline(num_steps), numeric_cols))
    if categorical_cols:
        transformers.append(("cat", Pipeline(cat_steps), categorical_cols))

    if not transformers:
        raise ModelingError("No valid numeric or categorical predictor columns remain after preprocessing checks.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _make_classifier(model_name: str, class_weight: str | None, random_state: int) -> Any:
    if model_name == "Logistic Regression":
        return LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=random_state)
    if model_name == "Decision Tree":
        return DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=5,
            class_weight=class_weight,
            random_state=random_state,
        )
    if model_name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_leaf=3,
            class_weight=class_weight,
            random_state=random_state,
            n_jobs=1,
        )
    raise ValueError(f"Unsupported model name: {model_name}")


def _extract_feature_importance(
    pipeline: Pipeline,
    model_name: str,
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Extract both transformed-level and aggregated original-feature importance tables.
    """
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["classifier"]

    try:
        raw_names = list(preprocessor.get_feature_names_out())
    except Exception:
        raw_names = [f"feature_{i}" for i in range(len(numeric_cols) + len(categorical_cols))]

    if model_name == "Logistic Regression":
        coefs = clf.coef_.ravel()
        values = np.abs(coefs)
        signed = coefs
    else:
        values = np.asarray(clf.feature_importances_, dtype=float)
        signed = values

    # Map transformed feature names back to base feature name
    base_names: list[str] = []
    clean_transformed_names: list[str] = []
    all_base_candidates = sorted(numeric_cols + categorical_cols, key=len, reverse=True)

    for fname in raw_names:
        stripped = fname.split("__", 1)[-1]
        clean_transformed_names.append(stripped)
        if fname.startswith("num__"):
            base = stripped
        elif fname.startswith("cat__"):
            matched_base = stripped
            for cand in all_base_candidates:
                if stripped == cand or stripped.startswith(f"{cand}_"):
                    matched_base = cand
                    break
            base = matched_base
        else:
            base = stripped
        base_names.append(base)

    transformed_df = pd.DataFrame(
        {
            "transformed_feature": clean_transformed_names,
            "source_feature": base_names,
            "importance": values,
            "signed_value": signed,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)

    aggregated_df = (
        transformed_df.groupby("source_feature", as_index=False)["importance"]
        .sum()
        .sort_values("importance", ascending=False, ignore_index=True)
    )
    total_imp = aggregated_df["importance"].sum()
    if total_imp > 0:
        aggregated_df["relative_share"] = aggregated_df["importance"] / total_imp
    else:
        aggregated_df["relative_share"] = 0.0

    return aggregated_df, transformed_df


def prepare_predictor_columns(
    df: pd.DataFrame,
    excluded_cols: list[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """
    Determine predictor columns by excluding targets, identifiers, and protected attributes.
    """
    default_excluded = get_default_excluded_predictors(df)
    if excluded_cols is not None:
        excluded_map: dict[str, str] = {}
        for col in excluded_cols:
            if col in df.columns:
                excluded_map[col] = default_excluded.get(col, "Excluded by user configuration")
        # Always enforce target columns are excluded
        for t in ("is_fraud", "loan_default"):
            if t in df.columns:
                excluded_map[t] = "Target outcome column"
    else:
        excluded_map = default_excluded

    predictor_cols = [str(c) for c in df.columns if str(c) not in excluded_map]
    return predictor_cols, excluded_map


def _build_error_label(actual: int, predicted: int) -> str:
    if actual == 1 and predicted == 1:
        return "True Positive (Correct)"
    if actual == 0 and predicted == 0:
        return "True Negative (Correct)"
    if actual == 0 and predicted == 1:
        return "False Positive"
    return "False Negative"


def train_supervised_models(
    df: pd.DataFrame,
    target_col: str,
    model_names: list[str] | tuple[str, ...] = MODEL_NAMES,
    test_size: float = 0.25,
    scaler_type: str = "standard",
    class_weight: str | None = "balanced",
    excluded_cols: list[str] | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Train supervised classification models for a binary target (`is_fraud` or `loan_default`)
    with strict train-only preprocessing via Scikit-learn Pipelines.
    """
    if df is None or df.empty:
        raise ModelingError("No dataset is loaded.")
    if target_col not in df.columns:
        raise TargetValidationError(
            f"Target column '{target_col}' is not mapped or present in the current dataset."
        )
    if not (0.05 <= test_size <= 0.50):
        raise ModelingError("Test dataset proportion must be between 0.05 and 0.50.")
    if not model_names:
        raise ModelingError("Please select at least one model to train.")

    norm_target, target_info = normalize_binary_target(df[target_col], target_name=target_col)

    valid_mask = norm_target.notna()
    df_valid = df.loc[valid_mask].copy()
    y = norm_target.loc[valid_mask].astype(int)

    predictor_cols, excluded_map = prepare_predictor_columns(df_valid, excluded_cols=excluded_cols)
    if not predictor_cols:
        raise ModelingError(
            "No predictor columns remain after excluding target, identifier, and protected columns."
        )

    X = df_valid[predictor_cols].copy()

    # Check stratified split feasibility
    min_count = int(y.value_counts().min())
    if int(np.floor(min_count * test_size)) < 1 or int(np.floor(min_count * (1.0 - test_size))) < 1:
        raise TargetValidationError(
            f"Minority class in '{target_col}' has only {min_count} observation(s), which is too small "
            f"for a stratified {test_size:.0%} test split. Provide more labelled minority examples or adjust test size."
        )

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Fit sanitizer ONLY on training data to prevent leakage
    sanitizer = FeatureSanitizer()
    X_train_clean = sanitizer.fit_transform(X_train_raw)
    X_test_clean = sanitizer.transform(X_test_raw)

    numeric_cols = sanitizer.output_numeric_cols_
    categorical_cols = sanitizer.output_categorical_cols_

    if not numeric_cols and not categorical_cols:
        raise ModelingError(
            "All candidate predictor columns were constant, all-missing, or unusable in the training split."
        )

    # Reference columns for prediction review display (kept outside model predictors!)
    review_id_cols = [c for c in ("transaction_id", "customer_id", "account_id") if c in df_valid.columns]

    models_output: dict[str, dict[str, Any]] = {}
    metrics_rows: list[dict[str, Any]] = []

    for m_name in model_names:
        preprocessor = build_preprocessor(numeric_cols, categorical_cols, scaler_type=scaler_type)
        clf = _make_classifier(m_name, class_weight=class_weight, random_state=random_state)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", clf),
            ]
        )

        pipeline.fit(X_train_clean, y_train)
        y_pred = pipeline.predict(X_test_clean)
        y_prob = pipeline.predict_proba(X_test_clean)[:, 1]

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_prob)) if y_test.nunique() > 1 else float("nan")
        pr_auc = float(average_precision_score(y_test, y_prob)) if y_test.nunique() > 1 else float("nan")

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        fpr, tpr, roc_thresh = roc_curve(y_test, y_prob)
        pr_prec, pr_rec, pr_thresh = precision_recall_curve(y_test, y_prob)

        agg_imp, trans_imp = _extract_feature_importance(
            pipeline, m_name, numeric_cols=numeric_cols, categorical_cols=categorical_cols
        )

        review_df = pd.DataFrame(index=X_test_raw.index)
        review_df["row_index"] = X_test_raw.index
        for rid in review_id_cols:
            review_df[rid] = df_valid.loc[X_test_raw.index, rid].values
        review_df["actual_class"] = y_test.values
        review_df["predicted_class"] = y_pred
        review_df["predicted_probability"] = np.round(y_prob, 4)
        review_df["classification_outcome"] = [
            _build_error_label(int(a), int(p)) for a, p in zip(y_test.values, y_pred)
        ]
        # Include a few key features if present for human review
        for extra_col in ("transaction_amount", "credit_score", "loan_amount", "debt_to_income_ratio"):
            if extra_col in X_test_raw.columns:
                review_df[extra_col] = X_test_raw[extra_col].values

        metrics_dict = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1 Score": f1,
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc,
        }
        metrics_rows.append({"Model": m_name, **metrics_dict})

        models_output[m_name] = {
            "pipeline": pipeline,
            "metrics": metrics_dict,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
            "roc_curve": {"fpr": fpr, "tpr": tpr, "thresholds": roc_thresh},
            "pr_curve": {"precision": pr_prec, "recall": pr_rec, "thresholds": pr_thresh},
            "y_test": y_test.to_numpy(),
            "y_pred": y_pred,
            "y_prob": y_prob,
            "feature_importance": agg_imp,
            "transformed_importance": trans_imp,
            "predictions_df": review_df.reset_index(drop=True),
        }

    metrics_df = pd.DataFrame(metrics_rows)
    logger.info("Trained %d supervised model(s) for target '%s' on %d train / %d test rows",
                len(models_output), target_col, len(y_train), len(y_test))

    return {
        "target_col": target_col,
        "target_info": target_info,
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "test_size": float(test_size),
        "test_prevalence": float(y_test.mean()),
        "predictor_cols": predictor_cols,
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "excluded_cols": excluded_map,
        "dropped_in_fit": sanitizer.dropped_cols_,
        "metrics_df": metrics_df,
        "models": models_output,
    }


def compute_threshold_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute classification metrics and confusion counts at a chosen probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "y_pred": y_pred,
    }


def compute_threshold_curve(y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    """Compute Precision, Recall, and F1 across a grid of thresholds from 0.05 to 0.95."""
    thresholds = np.round(np.linspace(0.05, 0.95, 37), 3)
    rows = []
    for t in thresholds:
        m = compute_threshold_metrics(y_true, y_prob, float(t))
        rows.append(
            {
                "threshold": m["threshold"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1 Score": m["f1"],
            }
        )
    return pd.DataFrame(rows)


def run_anomaly_screening(
    df: pd.DataFrame,
    contamination: float = 0.05,
    n_estimators: int = 150,
    scaler_type: str = "standard",
    excluded_cols: list[str] | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """
    Perform unsupervised anomaly screening using Isolation Forest.

    Note: Outputs anomaly flags and relative anomaly scores for exploratory screening,
    NOT confirmed fraud labels or calibrated fraud probabilities.
    """
    if df is None or df.empty:
        raise ModelingError("No dataset is loaded for anomaly screening.")
    if not (0.005 <= contamination <= 0.45):
        raise ModelingError("Contamination parameter must be between 0.005 and 0.45.")
    if len(df) < 10:
        raise ModelingError("At least 10 records are required for Isolation Forest anomaly screening.")

    predictor_cols, excluded_map = prepare_predictor_columns(df, excluded_cols=excluded_cols)
    if not predictor_cols:
        raise ModelingError(
            "No predictor columns remain after excluding targets, identifiers, and protected columns."
        )

    X = df[predictor_cols].copy()
    sanitizer = FeatureSanitizer()
    X_clean = sanitizer.fit_transform(X)

    numeric_cols = sanitizer.output_numeric_cols_
    categorical_cols = sanitizer.output_categorical_cols_
    if not numeric_cols and not categorical_cols:
        raise ModelingError("No valid numeric or categorical features remain for anomaly screening.")

    preprocessor = build_preprocessor(numeric_cols, categorical_cols, scaler_type=scaler_type)
    iso = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
        n_jobs=1,
    )
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", iso)])
    pipeline.fit(X_clean)

    raw_preds = pipeline.predict(X_clean)  # -1 = anomaly, 1 = normal
    # Higher decision_function = more normal; negate so higher score = more unusual
    raw_decision = pipeline.named_steps["model"].decision_function(
        pipeline.named_steps["preprocessor"].transform(X_clean)
    )
    anomaly_score = np.round(-raw_decision, 4)
    anomaly_flag = (raw_preds == -1).astype(int)

    results_df = df.copy()
    results_df["anomaly_flag"] = anomaly_flag
    results_df["screening_status"] = np.where(
        anomaly_flag == 1, "Unusual / Needs Review", "Normal Pattern"
    )
    results_df["anomaly_score"] = anomaly_score

    top_anomalies = (
        results_df[results_df["anomaly_flag"] == 1]
        .sort_values("anomaly_score", ascending=False)
        .reset_index(drop=True)
    )

    logger.info(
        "Completed Isolation Forest screening on %d rows (%d flagged unusual at contamination=%.3f)",
        len(df),
        int(anomaly_flag.sum()),
        contamination,
    )

    return {
        "contamination": float(contamination),
        "n_estimators": int(n_estimators),
        "total_records": int(len(df)),
        "anomaly_count": int(anomaly_flag.sum()),
        "normal_count": int((anomaly_flag == 0).sum()),
        "anomaly_rate": float(anomaly_flag.mean()),
        "predictor_cols": predictor_cols,
        "excluded_cols": excluded_map,
        "dropped_in_fit": sanitizer.dropped_cols_,
        "results_df": results_df,
        "top_anomalies": top_anomalies,
    }
