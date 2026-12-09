"""Data quality analysis, missingness diagnostics, and preprocessing configuration."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from utils.modeling import TargetValidationError, normalize_binary_target
from utils.security import detect_identifier_columns, detect_protected_columns, get_default_excluded_predictors
from utils.state import clear_model_results, get_active_dataframe
from utils.visuals import plot_missing_values, plot_target_distribution


def compute_column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Compute column-level quality metrics: dtype, missing count/%, unique count, and detected role."""
    n_rows = max(len(df), 1)
    id_cols = detect_identifier_columns(df, exclude_cols=("is_fraud", "loan_default"))
    prot_cols = detect_protected_columns(df)

    rows: list[dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        missing_cnt = int(s.isna().sum())
        missing_pct = (missing_cnt / n_rows) * 100
        unique_cnt = int(s.nunique(dropna=True))

        if col in ("is_fraud", "loan_default"):
            role = "Target (Outcome)"
        elif col in id_cols:
            role = "Identifier (Excluded)"
        elif col in prot_cols:
            role = "Protected Attribute (Excluded)"
        elif pd.api.types.is_numeric_dtype(s):
            role = "Numeric Predictor"
        elif pd.api.types.is_datetime64_any_dtype(s):
            role = "Datetime"
        else:
            role = "Categorical / Text"

        rows.append(
            {
                "column": str(col),
                "dtype": str(s.dtype),
                "role": role,
                "missing_count": missing_cnt,
                "missing_pct": round(missing_pct, 2),
                "unique_values": unique_cnt,
                "is_constant": unique_cnt <= 1,
            }
        )

    return pd.DataFrame(rows)


def compute_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive summary statistics for numeric columns."""
    num_df = df.select_dtypes(include=["number"])
    if num_df.empty:
        return pd.DataFrame()
    desc = num_df.describe().T
    desc["median"] = num_df.median()
    desc["missing_count"] = num_df.isna().sum()
    desc = desc[["count", "missing_count", "mean", "std", "min", "25%", "median", "75%", "max"]]
    return desc.reset_index().rename(columns={"index": "column"})


def compute_categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute summary statistics for categorical/object columns."""
    cat_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if not cat_cols:
        return pd.DataFrame()
    rows = []
    for col in cat_cols:
        s = df[col]
        non_null = s.dropna()
        mode_series = non_null.mode()
        top_val = str(mode_series.iloc[0]) if not mode_series.empty else "N/A"
        top_freq = int((non_null == mode_series.iloc[0]).sum()) if not mode_series.empty else 0
        rows.append(
            {
                "column": str(col),
                "non_null_count": int(len(non_null)),
                "missing_count": int(s.isna().sum()),
                "unique_categories": int(non_null.nunique()),
                "most_frequent": top_val,
                "top_frequency": top_freq,
            }
        )
    return pd.DataFrame(rows)


def remove_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove exact duplicate rows and return (deduplicated_df, removed_count)."""
    before = len(df)
    dedup = df.drop_duplicates().reset_index(drop=True)
    removed = before - len(dedup)
    return dedup, removed


def render_data_preprocessing() -> None:
    """Render the Data Preprocessing & Quality Analysis page."""
    st.title("Data preprocessing and quality analysis", icon=":material/cleaning_services:")
    st.caption(
        "Inspect dataset dimensions, missing values, duplicates, feature distributions, target class balance, "
        "and leakage-free Scikit-learn pipeline settings."
    )

    df = get_active_dataframe()
    if df is None:
        st.info(
            "No dataset is currently loaded. Go to **Data Upload & Column Mapping** to upload a file or load a sample dataset.",
            icon=":material/info:",
        )
        return

    if st.session_state.get("mapped_df") is None:
        st.warning(
            "Using raw cleaned columns because canonical column mapping has not been confirmed yet. "
            "Confirm mapping in **Data Upload & Column Mapping** for full canonical alignment.",
            icon=":material/warning:",
        )

    # Top dimension & quality KPIs
    n_rows, n_cols = df.shape
    missing_total = int(df.isna().sum().sum())
    dup_total = int(df.duplicated().sum())
    profile_df = compute_column_profile(df)
    constant_cols = profile_df[profile_df["is_constant"]]["column"].tolist()

    kcols = st.columns(4)
    kcols[0].metric("Rows", f"{n_rows:,}", border=True, height="stretch")
    kcols[1].metric("Columns", f"{n_cols:,}", border=True, height="stretch")
    kcols[2].metric("Missing cells", f"{missing_total:,}", border=True, height="stretch")
    kcols[3].metric("Exact duplicates", f"{dup_total:,}", border=True, height="stretch")

    # User-controlled duplicate removal (never drop large portions silently)
    if dup_total > 0:
        with st.container(border=True):
            dup_pct = dup_total / max(n_rows, 1)
            st.warning(
                f"Detected **{dup_total:,} exact duplicate row(s)** ({dup_pct:.2%} of records). "
                "BankShield never deletes records automatically without your confirmation.",
                title="Duplicate records detected",
                icon=":material/content_copy:",
            )
            if st.button(
                f"Remove {dup_total:,} exact duplicate row(s) from active dataset",
                icon=":material/delete_outline:",
                key="btn_remove_duplicates",
            ):
                dedup_df, removed = remove_exact_duplicates(df)
                if st.session_state.get("mapped_df") is not None:
                    st.session_state["mapped_df"] = dedup_df
                else:
                    st.session_state["raw_df"] = dedup_df
                st.session_state["duplicates_removed_count"] = (
                    st.session_state.get("duplicates_removed_count", 0) + removed
                )
                clear_model_results()
                st.success(f"Removed {removed:,} duplicate row(s) and cleared stale model results.", icon=":material/check_circle:")
                st.rerun()

    if constant_cols:
        st.info(
            "Constant / single-value columns detected (excluded automatically during pipeline fitting): "
            + ", ".join(f"`{c}`" for c in constant_cols),
            icon=":material/info:",
        )

    # Column profiling table & missingness chart
    col_tab, stat_tab, target_tab, pipeline_tab = st.tabs(
        [
            ":material/table_chart: Column Profile & Missingness",
            ":material/bar_chart: Summary Statistics",
            ":material/pie_chart: Target Distributions",
            ":material/tune: Pipeline & Exclusions",
        ]
    )

    with col_tab:
        st.dataframe(
            profile_df,
            hide_index=True,
            column_config={
                "missing_pct": st.column_config.NumberColumn("Missing %", format="%.2f%%"),
            },
            alt="Column data types, detected roles, missing counts, and unique value counts",
        )
        fig_missing = plot_missing_values(profile_df)
        st.plotly_chart(
            fig_missing,
            width="stretch",
            alt="Horizontal bar chart of missing value percentage per column",
        )
        with st.expander("Data preview (top 50 rows)", icon=":material/preview:"):
            st.dataframe(df.head(50), hide_index=True, alt="Preview of top 50 rows of active dataset")

    with stat_tab:
        st.subheader("Numerical variables", icon=":material/numbers:")
        num_summary = compute_numeric_summary(df)
        if num_summary.empty:
            st.info("No numerical columns found.", icon=":material/info:")
        else:
            st.dataframe(
                num_summary,
                hide_index=True,
                alt="Summary statistics for numerical columns",
            )

        st.subheader("Categorical & date variables", icon=":material/category:")
        cat_summary = compute_categorical_summary(df)
        if cat_summary.empty:
            st.info("No categorical or text columns found.", icon=":material/info:")
        else:
            st.dataframe(
                cat_summary,
                hide_index=True,
                alt="Summary statistics for categorical and text columns",
            )

    with target_tab:
        t_cols = st.columns(2)
        for idx, (t_col, t_label) in enumerate(
            [("is_fraud", "Transaction Fraud (is_fraud)"), ("loan_default", "Loan Default (loan_default)")]
        ):
            with t_cols[idx].container(border=True):
                st.markdown(f"**{t_label}**")
                if t_col not in df.columns:
                    st.info(f"Target `{t_col}` is not available in the active dataset.", icon=":material/info:")
                else:
                    try:
                        norm_s, info = normalize_binary_target(df[t_col], target_name=t_col)
                        counts_df = pd.DataFrame(
                            {
                                "class_label": ["Negative (0)", "Positive (1)"],
                                "count": [info["class_0_count"], info["class_1_count"]],
                                "label_text": [
                                    f"{info['class_0_count']:,} ({1 - info['positive_rate']:.1%})",
                                    f"{info['class_1_count']:,} ({info['positive_rate']:.1%})",
                                ],
                            }
                        )
                        st.plotly_chart(
                            plot_target_distribution(counts_df, t_label),
                            width="stretch",
                            alt=f"Class distribution chart for {t_label}",
                        )
                        if info["missing_target_rows"] > 0:
                            st.caption(
                                f"{info['missing_target_rows']:,} row(s) have missing target labels and will be excluded when training `{t_col}`."
                            )
                    except TargetValidationError as exc:
                        st.warning(str(exc), icon=":material/warning:")

    with pipeline_tab:
        st.markdown(
            """
            **Leakage-free Scikit-learn pipeline safeguards:**
            - All imputation, encoding, scaling, and constant-column checks are fitted **exclusively on the training split**.
            - **Numerical predictors:** Median imputation (`SimpleImputer(strategy="median")`) + optional scaling.
            - **Categorical predictors:** Most-frequent imputation (`SimpleImputer(strategy="most_frequent")`) + `OneHotEncoder(handle_unknown="ignore")`.
            - **Identifier & protected columns:** Excluded from predictors by default to prevent memorization and demographic bias.
            """
        )

        scaler_options = {"standard": "StandardScaler (mean 0, unit variance)", "robust": "RobustScaler (median & IQR)", "none": "No scaling"}
        current_scaler = st.session_state.get("scaler_type", "standard")
        chosen_scaler = st.selectbox(
            "Numeric feature scaling method (applied inside training pipeline)",
            options=list(scaler_options.keys()),
            index=list(scaler_options.keys()).index(current_scaler),
            format_func=lambda k: scaler_options[k],
            key="preprocessing_scaler_select",
        )
        if chosen_scaler != current_scaler:
            st.session_state["scaler_type"] = chosen_scaler
            clear_model_results()
            st.info("Scaling method updated; prior model results cleared.", icon=":material/info:")

        default_excl = get_default_excluded_predictors(df)
        non_target_cols = [c for c in df.columns if c not in ("is_fraud", "loan_default")]
        current_excl = st.session_state.get("excluded_predictors")
        if current_excl is None:
            current_excl = [c for c in default_excl if c in non_target_cols]
        else:
            current_excl = [c for c in current_excl if c in non_target_cols]

        selected_excl = st.multiselect(
            "Columns excluded from model predictors (targets are always excluded)",
            options=non_target_cols,
            default=current_excl,
            key="preprocessing_excluded_multiselect",
            help="Identifiers and protected demographic attributes are selected for exclusion by default.",
        )
        if set(selected_excl) != set(current_excl):
            st.session_state["excluded_predictors"] = selected_excl
            clear_model_results()

        if default_excl:
            excl_rows = [{"Column": k, "Default Exclusion Reason": v} for k, v in default_excl.items()]
            st.dataframe(
                pd.DataFrame(excl_rows),
                hide_index=True,
                alt="Automatically detected target, identifier, and protected columns excluded by default",
            )
