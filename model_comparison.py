"""Model Comparison dashboard comparing actually trained models."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.visuals import plot_model_comparison, plot_pr_curves, plot_roc_curves

ALL_METRICS = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "PR-AUC"]


def render_model_comparison() -> None:
    """Render the Model Comparison page."""
    st.title("Model comparison", icon=":material/compare_arrows:")
    st.caption(
        "Compare trained Logistic Regression, Decision Tree, and Random Forest models across evaluation metrics. "
        "Only models that have actually been trained on the active dataset are shown."
    )

    fraud_res = st.session_state.get("fraud_results")
    default_res = st.session_state.get("default_results")

    task_choice = st.segmented_control(
        "Select prediction task",
        options=["Fraud Detection", "Credit Default Prediction"],
        default="Fraud Detection",
        required=True,
        key="comparison_task_selector",
    )

    active_res = fraud_res if task_choice == "Fraud Detection" else default_res
    if active_res is None:
        target_page = "Fraud Detection" if task_choice == "Fraud Detection" else "Credit Default Prediction"
        st.info(
            f"No trained models are available yet for **{task_choice}**. "
            f"Go to **{target_page}** to train models first.",
            icon=":material/info:",
        )
        return

    metrics_df: pd.DataFrame = active_res["metrics_df"].copy()

    # Metric selection & ranking controls
    with st.container(border=True):
        c1, c2 = st.columns([2, 1], vertical_alignment="bottom")
        with c1:
            selected_metrics = st.pills(
                "Select metrics to compare",
                options=ALL_METRICS,
                selection_mode="multi",
                default=ALL_METRICS,
                key="comparison_metrics_pills",
            )
        with c2:
            rank_by = st.selectbox(
                "Rank models by",
                options=ALL_METRICS,
                index=ALL_METRICS.index("PR-AUC"),
                key="comparison_rank_select",
            )

    if not selected_metrics:
        st.warning("Select at least one evaluation metric above to display the comparison.", icon=":material/warning:")
        return

    ranked_df = metrics_df.sort_values(rank_by, ascending=False, ignore_index=True)
    ranked_df.insert(0, "Rank", range(1, len(ranked_df) + 1))

    top_model = ranked_df.iloc[0]["Model"]
    top_score = ranked_df.iloc[0][rank_by]

    k1, k2, k3 = st.columns(3)
    k1.metric("Top-ranked model", str(top_model), border=True, height="stretch")
    k2.metric(f"Best {rank_by}", f"{top_score:.4f}", border=True, height="stretch")
    k3.metric("Test set records", f"{active_res['test_rows']:,}", border=True, height="stretch")

    st.subheader("Ranked model performance table", icon=":material/leaderboard:")
    display_cols = ["Rank", "Model"] + list(selected_metrics)
    st.dataframe(
        ranked_df[display_cols],
        hide_index=True,
        column_config={
            m: st.column_config.NumberColumn(m, format="%.4f") for m in selected_metrics
        },
        alt=f"Model performance ranking table for {task_choice} ordered by {rank_by}",
    )

    st.plotly_chart(
        plot_model_comparison(metrics_df, list(selected_metrics)),
        width="stretch",
        alt=f"Interactive grouped bar chart comparing {', '.join(selected_metrics)} across models for {task_choice}",
    )

    col_roc, col_pr = st.columns(2)
    with col_roc:
        st.plotly_chart(
            plot_roc_curves(active_res["models"]),
            width="stretch",
            alt=f"ROC curve comparison for {task_choice}",
        )
    with col_pr:
        st.plotly_chart(
            plot_pr_curves(active_res["models"], prevalence=active_res["test_prevalence"]),
            width="stretch",
            alt=f"Precision-Recall curve comparison for {task_choice}",
        )
