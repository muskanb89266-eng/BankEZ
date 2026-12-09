"""Unsupervised Anomaly Detection module using Isolation Forest."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.modeling import ModelingError, run_anomaly_screening
from utils.state import get_active_dataframe
from utils.visuals import plot_anomaly_score_distribution


def render_anomaly_detection() -> None:
    """Render the Unsupervised Anomaly Detection page."""
    st.title("Unsupervised anomaly detection", icon=":material/radar:")
    st.caption(
        "Screen banking transactions and accounts for unusual multivariate patterns using Isolation Forest — "
        "works even when `is_fraud` and `loan_default` labels are unavailable."
    )

    st.warning(
        "Isolation Forest produces unsupervised anomaly scores for **exploratory screening** only. "
        "Anomaly scores are **not fraud probabilities**, and an anomaly flag is **not confirmed fraud** — "
        "flagged observations require analyst investigation.",
        title="Interpretation notice: exploratory screening only",
        icon=":material/warning:",
    )

    df = get_active_dataframe()
    if df is None:
        st.info(
            "No dataset is loaded. Upload a dataset in **Data Upload & Column Mapping** to run anomaly screening.",
            icon=":material/info:",
        )
        return

    with st.container(border=True):
        st.subheader("Isolation Forest screening parameters", icon=":material/tune:")
        c1, c2 = st.columns(2)
        with c1:
            contamination = st.slider(
                "Contamination (expected proportion of unusual observations)",
                min_value=0.01,
                max_value=0.20,
                value=0.05,
                step=0.01,
                key="anomaly_contamination_slider",
            )
        with c2:
            n_estimators = st.slider(
                "Number of isolation trees",
                min_value=50,
                max_value=300,
                value=150,
                step=25,
                key="anomaly_estimators_slider",
            )

        if st.button(
            "Run anomaly screening",
            type="primary",
            icon=":material/search_check:",
            key="btn_run_anomaly",
        ):
            try:
                with st.spinner("Running Isolation Forest screening..."):
                    res = run_anomaly_screening(
                        df=df,
                        contamination=contamination,
                        n_estimators=n_estimators,
                        scaler_type=st.session_state.get("scaler_type", "standard"),
                        excluded_cols=st.session_state.get("excluded_predictors"),
                        random_state=42,
                    )
                st.session_state["anomaly_results"] = res
                st.success(
                    f"Screened {res['total_records']:,} records and flagged {res['anomaly_count']:,} unusual observation(s) for review.",
                    icon=":material/check_circle:",
                )
            except ModelingError as exc:
                st.error(str(exc), title="Anomaly screening error", icon=":material/error:")
                return

    res = st.session_state.get("anomaly_results")
    if res is None:
        st.info("Adjust the contamination parameter and click **Run anomaly screening** above.", icon=":material/info:")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total screened", f"{res['total_records']:,}", border=True, height="stretch")
    k2.metric("Flagged unusual", f"{res['anomaly_count']:,}", border=True, height="stretch")
    k3.metric("Normal pattern", f"{res['normal_count']:,}", border=True, height="stretch")
    k4.metric("Flagged rate", f"{res['anomaly_rate']:.2%}", border=True, height="stretch")

    results_df: pd.DataFrame = res["results_df"]
    st.plotly_chart(
        plot_anomaly_score_distribution(results_df),
        width="stretch",
        alt="Histogram of Isolation Forest anomaly scores comparing normal and unusual observations",
    )

    st.subheader("Top unusual observations (ranked by anomaly score)", icon=":material/priority_high:")
    top_anomalies: pd.DataFrame = res["top_anomalies"]
    if top_anomalies.empty:
        st.info("No observations were flagged as unusual at the selected contamination setting.", icon=":material/info:")
    else:
        max_show = st.slider(
            "Maximum unusual observations to display",
            min_value=10,
            max_value=min(200, max(10, len(top_anomalies))),
            value=min(50, len(top_anomalies)),
            step=10,
            key="anomaly_top_n_slider",
        )
        st.dataframe(
            top_anomalies.head(max_show),
            hide_index=True,
            column_config={
                "anomaly_score": st.column_config.NumberColumn("Anomaly Score", format="%.4f"),
                "anomaly_flag": st.column_config.NumberColumn("Flag", format="%d"),
            },
            alt="Top unusual observations flagged by Isolation Forest ordered by anomaly score",
        )

    csv_bytes = results_df.sort_values("anomaly_score", ascending=False).to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download full anomaly screening results (CSV)",
        data=csv_bytes,
        file_name="bankshield_anomaly_screening_results.csv",
        mime="text/csv",
        icon=":material/download:",
        key="btn_download_anomaly_csv",
    )
