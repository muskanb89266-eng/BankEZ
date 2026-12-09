"""Model Insights: feature importance, coefficients, error analysis, and probability threshold explorer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from utils.modeling import compute_threshold_curve, compute_threshold_metrics
from utils.visuals import (
    plot_feature_importance,
    plot_probability_distribution,
    plot_threshold_metrics,
)


def render_model_insights() -> None:
    """Render the Model Insights & Threshold Explorer page."""
    st.title("Model insights and error analysis", icon=":material/insights:")
    st.caption(
        "Examine influential features, Logistic Regression coefficient magnitudes, classification errors, "
        "and how decision probability thresholds reshape precision-recall trade-offs."
    )

    st.info(
        "Feature importance and regression coefficients reflect **statistical associations** within the training data. "
        "They do **not** prove causal relationships.",
        title="Analytical interpretation caveat",
        icon=":material/info:",
    )

    fraud_res = st.session_state.get("fraud_results")
    default_res = st.session_state.get("default_results")

    task_choice = st.segmented_control(
        "Select trained task",
        options=["Fraud Detection", "Credit Default Prediction"],
        default="Fraud Detection",
        required=True,
        key="insights_task_selector",
    )

    active_res = fraud_res if task_choice == "Fraud Detection" else default_res
    if active_res is None:
        target_page = "Fraud Detection" if task_choice == "Fraud Detection" else "Credit Default Prediction"
        st.info(
            f"No trained models found for **{task_choice}**. Train models in **{target_page}** first.",
            icon=":material/info:",
        )
        return

    trained_names = list(active_res["models"].keys())
    selected_model = st.segmented_control(
        "Select trained model",
        options=trained_names,
        default=trained_names[0],
        required=True,
        key="insights_model_selector",
    )
    model_res = active_res["models"][selected_model]

    # Section 1: Feature importance & transformed features
    imp_tab, coef_tab, threshold_tab, error_tab = st.tabs(
        [
            ":material/bar_chart: Feature Importance",
            ":material/functions: Logistic Regression Coefficients",
            ":material/tune: Probability Threshold Explorer",
            ":material/troubleshoot: FP / FN Error Analysis",
        ]
    )

    with imp_tab:
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                plot_feature_importance(
                    model_res["feature_importance"],
                    title=f"Aggregated Feature Importance — {selected_model}",
                ),
                width="stretch",
                alt=f"Top original features ranked by aggregated importance for {selected_model}",
            )
        with c2:
            st.plotly_chart(
                plot_feature_importance(
                    model_res["transformed_importance"],
                    title=f"Most Influential Transformed Features — {selected_model}",
                    feature_col="transformed_feature",
                    value_col="importance",
                ),
                width="stretch",
                alt=f"Top encoded and scaled transformed features for {selected_model}",
            )

        st.dataframe(
            model_res["transformed_importance"].head(25),
            hide_index=True,
            column_config={
                "importance": st.column_config.NumberColumn("Magnitude / Importance", format="%.5f"),
                "signed_value": st.column_config.NumberColumn("Signed Value", format="%.5f"),
            },
            alt=f"Top 25 transformed features and importance values for {selected_model}",
        )

    with coef_tab:
        if "Logistic Regression" not in active_res["models"]:
            st.info(
                "Logistic Regression was not trained in the current run. Select Logistic Regression when training to inspect log-odds coefficients.",
                icon=":material/info:",
            )
        else:
            lr_trans = active_res["models"]["Logistic Regression"]["transformed_importance"].copy()
            lr_trans["direction"] = np.where(
                lr_trans["signed_value"] >= 0,
                "Positive association (higher risk score)",
                "Negative association (lower risk score)",
            )
            st.markdown(
                "Logistic Regression coefficients measure log-odds associations per standardized unit (or encoded category). "
                "Larger absolute magnitudes indicate stronger linear sensitivity in the fitted model."
            )
            st.plotly_chart(
                plot_feature_importance(
                    lr_trans,
                    title="Logistic Regression Signed Coefficients (Top 15 by Magnitude)",
                    feature_col="transformed_feature",
                    value_col="signed_value",
                    use_signed_colors=True,
                ),
                width="stretch",
                alt="Signed Logistic Regression coefficients for top 15 transformed features",
            )
            st.dataframe(
                lr_trans[["transformed_feature", "source_feature", "signed_value", "importance", "direction"]]
                .rename(
                    columns={
                        "transformed_feature": "Transformed Feature",
                        "source_feature": "Source Feature",
                        "signed_value": "Coefficient",
                        "importance": "Absolute Magnitude",
                        "direction": "Direction",
                    }
                )
                .head(25),
                hide_index=True,
                alt="Logistic Regression coefficient magnitudes and directions",
            )

    # Shared threshold explorer state
    y_test = model_res["y_test"]
    y_prob = model_res["y_prob"]

    with threshold_tab:
        st.markdown(
            """
            **Understanding the False Positive vs. False Negative trade-off:**
            - **Lowering the threshold** flags more cases as positive → increases **Recall** (fewer missed fraud/default cases, lower **False Negatives**), but creates more **False Positives** (more legitimate customers flagged or declined).
            - **Raising the threshold** requires higher model confidence → increases **Precision** (fewer false alarms, lower **False Positives**), but increases **False Negatives** (more actual fraud or default events missed).
            """
        )

        threshold = st.slider(
            "Classification probability threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.01,
            key=f"insights_threshold_{task_choice}_{selected_model}",
        )
        t_metrics = compute_threshold_metrics(y_test, y_prob, threshold)

        m_cols = st.columns(3)
        m_cols[0].metric("Precision", f"{t_metrics['precision']:.4f}", border=True, height="stretch")
        m_cols[1].metric("Recall", f"{t_metrics['recall']:.4f}", border=True, height="stretch")
        m_cols[2].metric("F1 Score", f"{t_metrics['f1']:.4f}", border=True, height="stretch")

        c_cols = st.columns(4)
        c_cols[0].metric("True Positives (TP)", f"{t_metrics['tp']:,}", border=True, height="stretch")
        c_cols[1].metric("True Negatives (TN)", f"{t_metrics['tn']:,}", border=True, height="stretch")
        c_cols[2].metric("False Positives (FP)", f"{t_metrics['fp']:,}", border=True, height="stretch")
        c_cols[3].metric("False Negatives (FN)", f"{t_metrics['fn']:,}", border=True, height="stretch")

        curve_df = compute_threshold_curve(y_test, y_prob)
        st.plotly_chart(
            plot_threshold_metrics(curve_df, current_threshold=threshold),
            width="stretch",
            alt=f"Precision, Recall, and F1 curves across thresholds for {selected_model}",
        )
        st.plotly_chart(
            plot_probability_distribution(y_test, y_prob, selected_model, threshold=threshold),
            width="stretch",
            alt=f"Predicted probability distribution with threshold marker at {threshold:.2f}",
        )

    with error_tab:
        err_thresh = st.slider(
            "Error review threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.01,
            key=f"insights_error_threshold_{task_choice}_{selected_model}",
        )
        err_stats = compute_threshold_metrics(y_test, y_prob, err_thresh)
        review_df = model_res["predictions_df"].copy()
        review_df["predicted_at_threshold"] = err_stats["y_pred"]

        fp_df = review_df[(review_df["actual_class"] == 0) & (review_df["predicted_at_threshold"] == 1)]
        fn_df = review_df[(review_df["actual_class"] == 1) & (review_df["predicted_at_threshold"] == 0)]

        e1, e2 = st.columns(2)
        e1.metric("False Positives at threshold", f"{len(fp_df):,}", border=True, height="stretch")
        e2.metric("False Negatives at threshold", f"{len(fn_df):,}", border=True, height="stretch")

        st.subheader("False Positive review (Negative cases flagged as Positive)", icon=":material/flag:")
        if fp_df.empty:
            st.success("No False Positives at this threshold.", icon=":material/check_circle:")
        else:
            st.dataframe(
                fp_df.sort_values("predicted_probability", ascending=False).head(150),
                hide_index=True,
                alt=f"False Positive cases for {selected_model} at threshold {err_thresh:.2f}",
            )

        st.subheader("False Negative review (Positive cases missed by model)", icon=":material/error_outline:")
        if fn_df.empty:
            st.success("No False Negatives at this threshold.", icon=":material/check_circle:")
        else:
            st.dataframe(
                fn_df.sort_values("predicted_probability", ascending=True).head(150),
                hide_index=True,
                alt=f"False Negative cases for {selected_model} at threshold {err_thresh:.2f}",
            )
