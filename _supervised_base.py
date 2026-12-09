"""Shared parameterized rendering helper for supervised classification modules."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.modeling import (
    MODEL_NAMES,
    ModelingError,
    TargetValidationError,
    normalize_binary_target,
    train_supervised_models,
)
from utils.state import get_active_dataframe
from utils.visuals import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_pr_curves,
    plot_probability_distribution,
    plot_roc_curves,
)


def render_supervised_task(
    *,
    page_title: str,
    page_icon: str,
    target_col: str,
    session_result_key: str,
    key_prefix: str,
    task_description: str,
    missing_target_guidance: str,
    positive_label_name: str,
) -> None:
    """Render a complete supervised classification workflow for a binary banking target."""
    st.title(page_title, icon=page_icon)
    st.caption(task_description)

    df = get_active_dataframe()
    if df is None:
        st.info(
            "No dataset is loaded. Upload a dataset and confirm column mapping in **Data Upload & Column Mapping** first.",
            icon=":material/info:",
        )
        return

    if target_col not in df.columns:
        st.warning(
            f"Target column `{target_col}` is not available or mapped in the current dataset.\n\n"
            f"{missing_target_guidance}",
            title=f"Missing target variable: {target_col}",
            icon=":material/warning:",
        )
        return

    # Validate target before offering training controls
    try:
        _, target_info = normalize_binary_target(df[target_col], target_name=target_col)
    except TargetValidationError as exc:
        st.error(
            f"{exc}\n\n{missing_target_guidance}",
            title=f"Cannot train supervised `{target_col}` model",
            icon=":material/error:",
        )
        return

    # Target summary banner
    t_cols = st.columns(4)
    t_cols[0].metric("Valid labelled rows", f"{target_info['valid_rows']:,}", border=True, height="stretch")
    t_cols[1].metric(f"{positive_label_name} (1)", f"{target_info['class_1_count']:,}", border=True, height="stretch")
    t_cols[2].metric("Negative class (0)", f"{target_info['class_0_count']:,}", border=True, height="stretch")
    t_cols[3].metric("Positive rate", f"{target_info['positive_rate']:.2%}", border=True, height="stretch")

    if target_info["missing_target_rows"] > 0:
        st.info(
            f"{target_info['missing_target_rows']:,} row(s) with missing `{target_col}` labels will be excluded from supervised training.",
            icon=":material/info:",
        )

    # Training configuration card
    with st.container(border=True):
        st.subheader("Training configuration", icon=":material/tune:")
        c1, c2, c3 = st.columns([2, 1, 1], vertical_alignment="bottom")
        with c1:
            selected_models = st.multiselect(
                "Models to train",
                options=list(MODEL_NAMES),
                default=list(MODEL_NAMES),
                key=f"{key_prefix}_models",
            )
        with c2:
            test_size = st.slider(
                "Test dataset proportion",
                min_value=0.15,
                max_value=0.40,
                value=0.25,
                step=0.05,
                key=f"{key_prefix}_test_size",
            )
        with c3:
            use_balanced = st.toggle(
                "Balanced class weights",
                value=True,
                key=f"{key_prefix}_balanced",
                help="Adjusts class weights inversely proportional to class frequency for imbalanced banking targets.",
            )

        train_clicked = st.button(
            f"Train {page_title.lower()} models",
            type="primary",
            icon=":material/model_training:",
            disabled=not bool(selected_models),
            key=f"{key_prefix}_train_btn",
        )

        if train_clicked:
            try:
                with st.spinner("Fitting leakage-free preprocessing pipelines and evaluating models..."):
                    results = train_supervised_models(
                        df=df,
                        target_col=target_col,
                        model_names=selected_models,
                        test_size=test_size,
                        scaler_type=st.session_state.get("scaler_type", "standard"),
                        class_weight="balanced" if use_balanced else None,
                        excluded_cols=st.session_state.get("excluded_predictors"),
                        random_state=42,
                    )
                st.session_state[session_result_key] = results
                st.success(
                    f"Trained {len(results['models'])} model(s) on {results['train_rows']:,} training rows and "
                    f"evaluated on {results['test_rows']:,} held-out test rows.",
                    icon=":material/check_circle:",
                )
            except (TargetValidationError, ModelingError, ValueError) as exc:
                st.error(str(exc), title="Training error", icon=":material/error:")
                return

    results = st.session_state.get(session_result_key)
    if results is None:
        st.info("Configure your split and click the train button above to generate model evaluations.", icon=":material/info:")
        return

    # Pipeline audit summary
    with st.expander("Leakage-free pipeline & predictor audit", icon=":material/verified_user:"):
        st.caption(
            f"Train rows: {results['train_rows']:,} | Test rows: {results['test_rows']:,} | "
            f"Numeric features: {len(results['numeric_features'])} | Categorical features: {len(results['categorical_features'])}"
        )
        st.markdown("**Active predictors:** " + ", ".join(f"`{c}`" for c in results["predictor_cols"]))
        if results["dropped_in_fit"]:
            st.markdown(
                "**Dropped during training fit:** "
                + ", ".join(f"`{k}` ({v})" for k, v in results["dropped_in_fit"].items())
            )

    # Evaluation metrics table & model performance comparison chart
    st.subheader("Evaluation metrics (test set)", icon=":material/scoreboard:")
    metrics_df: pd.DataFrame = results["metrics_df"]
    st.dataframe(
        metrics_df,
        hide_index=True,
        column_config={
            m: st.column_config.NumberColumn(m, format="%.4f")
            for m in ("Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "PR-AUC")
        },
        alt=f"Test set performance metrics across trained models for {target_col}",
    )

    st.plotly_chart(
        plot_model_comparison(metrics_df, ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "PR-AUC"]),
        width="stretch",
        alt=f"Grouped bar chart comparing Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC for {target_col}",
    )

    # ROC & PR curves across all trained models
    curve_col1, curve_col2 = st.columns(2)
    with curve_col1:
        st.plotly_chart(
            plot_roc_curves(results["models"]),
            width="stretch",
            alt=f"ROC curves comparing trained models for {target_col}",
        )
    with curve_col2:
        st.plotly_chart(
            plot_pr_curves(results["models"], prevalence=results["test_prevalence"]),
            width="stretch",
            alt=f"Precision-Recall curves comparing trained models for {target_col}",
        )

    # Per-model detailed diagnostics
    st.subheader("Detailed model diagnostics & error review", icon=":material/troubleshoot:")
    trained_names = list(results["models"].keys())
    selected_model = st.segmented_control(
        "Select model to inspect",
        options=trained_names,
        default=trained_names[0],
        required=True,
        key=f"{key_prefix}_inspect_model",
    )
    model_res = results["models"][selected_model]
    cm = model_res["confusion_matrix"]

    # Explicit confusion matrix KPI row (TP, TN, FP, FN)
    cm_kpis = st.columns(4)
    cm_kpis[0].metric("True Positive (TP)", f"{cm['tp']:,}", border=True, height="stretch")
    cm_kpis[1].metric("True Negative (TN)", f"{cm['tn']:,}", border=True, height="stretch")
    cm_kpis[2].metric("False Positive (FP)", f"{cm['fp']:,}", border=True, height="stretch")
    cm_kpis[3].metric("False Negative (FN)", f"{cm['fn']:,}", border=True, height="stretch")

    diag_c1, diag_c2 = st.columns(2)
    with diag_c1:
        st.plotly_chart(
            plot_confusion_matrix(cm["tn"], cm["fp"], cm["fn"], cm["tp"], selected_model),
            width="stretch",
            alt=f"Confusion matrix for {selected_model} showing TN, FP, FN, and TP counts",
        )
    with diag_c2:
        st.plotly_chart(
            plot_probability_distribution(model_res["y_test"], model_res["y_prob"], selected_model),
            width="stretch",
            alt=f"Predicted probability distribution split by actual class for {selected_model}",
        )

    st.plotly_chart(
        plot_feature_importance(
            model_res["feature_importance"],
            title=f"Top Predictor Importance / Magnitude — {selected_model}",
        ),
        width="stretch",
        alt=f"Horizontal bar chart of top predictor importance for {selected_model}",
    )

    # Prediction review table & CSV download
    st.subheader("Prediction review & download", icon=":material/fact_check:")
    preds_df: pd.DataFrame = model_res["predictions_df"]
    outcome_filter = st.pills(
        "Filter prediction outcomes",
        options=[
            "False Positive",
            "False Negative",
            "True Positive (Correct)",
            "True Negative (Correct)",
        ],
        selection_mode="multi",
        default=[],
        key=f"{key_prefix}_outcome_filter",
    )
    filtered_preds = (
        preds_df[preds_df["classification_outcome"].isin(outcome_filter)]
        if outcome_filter
        else preds_df
    )
    st.dataframe(
        filtered_preds.head(200),
        hide_index=True,
        column_config={
            "predicted_probability": st.column_config.NumberColumn("Predicted Prob", format="%.4f"),
        },
        alt=f"Test set prediction review table for {selected_model}",
    )
    st.caption(f"Showing {min(len(filtered_preds), 200):,} of {len(filtered_preds):,} filtered test records.")

    csv_bytes = filtered_preds.to_csv(index=False).encode("utf-8")
    st.download_button(
        label=f"Download {selected_model} predictions (CSV)",
        data=csv_bytes,
        file_name=f"bankshield_{target_col}_{selected_model.lower().replace(' ', '_')}_predictions.csv",
        mime="text/csv",
        icon=":material/download:",
        key=f"{key_prefix}_download_preds",
    )
