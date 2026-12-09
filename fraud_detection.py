"""Supervised Transaction Fraud Detection module."""

from __future__ import annotations

from modules._supervised_base import render_supervised_task


def render_fraud_detection() -> None:
    """Render the Transaction Fraud Detection page."""
    render_supervised_task(
        page_title="Transaction fraud detection",
        page_icon=":material/gpp_maybe:",
        target_col="is_fraud",
        session_result_key="fraud_results",
        key_prefix="fraud",
        task_description=(
            "Train supervised classification models on labelled transaction outcomes (`is_fraud`) "
            "using leakage-free training pipelines."
        ),
        missing_target_guidance=(
            "Supervised fraud detection requires labelled historical outcomes (`is_fraud` with both legitimate "
            "and fraudulent examples) so classifiers can learn decision boundaries and compute evaluation metrics. "
            "If your dataset has no fraud labels, use **Anomaly Detection** for exploratory unlabelled screening."
        ),
        positive_label_name="Fraud",
    )
