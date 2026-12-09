"""Overview dashboard page for BankShield."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from utils.data_loader import DataLoadError, load_dataset_file
from utils.modeling import TargetValidationError, normalize_binary_target
from utils.state import clear_mapping_and_results, get_active_dataframe


def _load_sample_csv() -> None:
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_banking_data.csv"
    try:
        raw_bytes = sample_path.read_bytes()
        df, meta = load_dataset_file(raw_bytes, filename=sample_path.name)
        clear_mapping_and_results()
        st.session_state["raw_df"] = df
        st.session_state["file_meta"] = meta
        st.session_state["file_bytes"] = raw_bytes
        st.session_state["file_signature"] = f"sample_csv:{len(raw_bytes)}"
        st.session_state["selected_sheet"] = None
        st.toast("Loaded synthetic sample CSV dataset.", icon=":material/check_circle:")
    except (OSError, DataLoadError) as exc:
        st.error(f"Could not load synthetic sample dataset: {exc}", icon=":material/error:")


def _target_status_summary(df: pd.DataFrame | None, target_name: str) -> tuple[str, str]:
    if df is None:
        return "Not loaded", "Load a dataset to inspect target availability."
    if target_name not in df.columns:
        return "Unavailable", f"Column `{target_name}` is not present or mapped yet."
    try:
        _, info = normalize_binary_target(df[target_name], target_name=target_name)
        return (
            f"Ready ({info['class_1_count']:,} positive / {info['class_0_count']:,} negative)",
            f"Positive rate: {info['positive_rate']:.2%} across {info['valid_rows']:,} valid rows.",
        )
    except TargetValidationError as exc:
        return "Invalid / Insufficient", str(exc)


def render_overview() -> None:
    """Render the BankShield Overview page."""
    st.title("BankShield – Banking Risk Intelligence & Predictive Analytics", icon=":material/shield:")
    st.markdown(
        "BankShield is an educational and analytical banking risk prototype for exploring transaction "
        "and credit datasets, auditing data quality, training supervised fraud and loan-default classifiers, "
        "screening unlabelled anomalies, and analyzing prediction trade-offs."
    )

    st.info(
        "This application is an analytical and educational prototype, not a production banking decision engine.",
        title="Educational prototype notice",
        icon=":material/info:",
    )

    active_df = get_active_dataframe()
    meta = st.session_state.get("file_meta")
    is_mapped = st.session_state.get("mapped_df") is not None

    # Dataset status bar
    with st.container(border=True):
        header_col, action_col = st.columns([3, 1], vertical_alignment="center")
        with header_col:
            st.subheader("Dataset status", icon=":material/database:")
            if active_df is not None and meta is not None:
                sheet_note = (
                    f" · Worksheet: `{meta['selected_sheet']}`"
                    if meta.get("selected_sheet")
                    else ""
                )
                mapping_badge = (
                    ":green-badge[Canonical mapping confirmed]"
                    if is_mapped
                    else ":orange-badge[Raw columns — confirm mapping in Data Upload]"
                )
                st.markdown(
                    f":green-badge[Loaded] **{meta['file_name']}** ({meta['file_type']}){sheet_note} · {mapping_badge}"
                )
            else:
                st.markdown(":gray-badge[No dataset loaded] Upload a CSV/Excel file or load the synthetic sample dataset.")
        with action_col:
            if active_df is None:
                st.button(
                    "Load sample dataset",
                    icon=":material/play_arrow:",
                    type="primary",
                    width="stretch",
                    on_click=_load_sample_csv,
                    key="overview_load_sample_btn",
                )

    # Core dataset KPIs
    if active_df is not None:
        n_records = len(active_df)
        n_cols = len(active_df.columns)
        missing_cells = int(active_df.isna().sum().sum())
        total_cells = max(n_records * n_cols, 1)
        missing_pct = (missing_cells / total_cells) * 100
        dup_count = int(active_df.duplicated().sum())
        dup_pct = (dup_count / max(n_records, 1)) * 100
    else:
        n_records = 0
        n_cols = 0
        missing_cells = 0
        missing_pct = 0.0
        dup_count = 0
        dup_pct = 0.0

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Records", f"{n_records:,}", border=True, height="stretch")
    kpi_cols[1].metric("Columns", f"{n_cols:,}", border=True, height="stretch")
    kpi_cols[2].metric(
        "Missing values",
        f"{missing_cells:,}",
        delta=f"{missing_pct:.2f}% of cells" if active_df is not None else None,
        delta_color="off",
        border=True,
        height="stretch",
    )
    kpi_cols[3].metric(
        "Duplicate records",
        f"{dup_count:,}",
        delta=f"{dup_pct:.2f}% of rows" if active_df is not None else None,
        delta_color="off",
        border=True,
        height="stretch",
    )

    # Target variable availability
    st.subheader("Available target variables", icon=":material/target:")
    fraud_status, fraud_detail = _target_status_summary(active_df, "is_fraud")
    default_status, default_detail = _target_status_summary(active_df, "loan_default")

    t_col1, t_col2 = st.columns(2)
    with t_col1.container(border=True, height="stretch"):
        st.markdown("**Transaction fraud target (`is_fraud`)**")
        st.markdown(f"Status: `{fraud_status}`")
        st.caption(fraud_detail)
    with t_col2.container(border=True, height="stretch"):
        st.markdown("**Loan default target (`loan_default`)**")
        st.markdown(f"Status: `{default_status}`")
        st.caption(default_detail)

    # Module descriptions
    st.subheader("Analytics modules", icon=":material/apps:")
    module_cards = [
        (
            "Data Upload & Column Mapping",
            ":material/upload_file:",
            "Upload CSV, XLSX, or XLS files, choose a single Excel worksheet cleanly, and map alias columns into canonical BankShield fields.",
        ),
        (
            "Data Preprocessing & Quality",
            ":material/cleaning_services:",
            "Inspect data types, missingness, duplicate rows, summary statistics, target balance, and leakage-free pipeline configuration.",
        ),
        (
            "Transaction Fraud Detection",
            ":material/gpp_maybe:",
            "Train Logistic Regression, Decision Tree, and Random Forest models on `is_fraud` with ROC/PR curves, confusion matrices, and prediction exports.",
        ),
        (
            "Credit Default Prediction",
            ":material/account_balance:",
            "Independently train and evaluate classifiers on `loan_default` with full classification diagnostics and error review tables.",
        ),
        (
            "Unsupervised Anomaly Detection",
            ":material/radar:",
            "Run Isolation Forest screening on labelled or unlabelled datasets to surface unusual observations requiring analyst investigation.",
        ),
        (
            "Model Comparison & Insights",
            ":material/analytics:",
            "Compare trained models side-by-side, inspect feature importance and coefficients, review false positives/negatives, and explore probability thresholds.",
        ),
    ]

    with st.grid(3, gap="medium"):
        for title, icon, desc in module_cards:
            with st.container(border=True, height="stretch"):
                st.markdown(f"**{icon} {title}**")
                st.caption(desc)
