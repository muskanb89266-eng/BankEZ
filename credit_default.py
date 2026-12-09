"""Supervised Credit / Loan Default Prediction module."""

from __future__ import annotations

from modules._supervised_base import render_supervised_task


def render_credit_default() -> None:
    """Render the Credit Default Prediction page."""
    render_supervised_task(
        page_title="Credit default prediction",
        page_icon=":material/account_balance:",
        target_col="loan_default",
        session_result_key="default_results",
        key_prefix="default",
        task_description=(
            "Independently train supervised classification models on labelled credit outcomes (`loan_default`) "
            "without requiring fraud labels."
        ),
        missing_target_guidance=(
            "Supervised credit default modeling requires labelled repayment outcomes (`loan_default` with both "
            "non-default and default examples). Map a default target column in **Data Upload & Column Mapping**, "
            "or use **Anomaly Detection** if your portfolio dataset is unlabelled."
        ),
        positive_label_name="Default",
    )
