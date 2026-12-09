"""BankShield – Banking Risk Intelligence & Predictive Analytics.

Streamlit multipage entrypoint. Run from repository root:
    streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import streamlit as st

from modules.anomaly_detection import render_anomaly_detection
from modules.credit_default import render_credit_default
from modules.data_preprocessing import render_data_preprocessing
from modules.data_upload import render_data_upload
from modules.fraud_detection import render_fraud_detection
from modules.model_comparison import render_model_comparison
from modules.model_insights import render_model_insights
from modules.overview import render_overview
from modules.privacy_security import render_privacy_security
from utils.state import get_active_dataframe, init_session_state

st.set_page_config(
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()

pages = [
    st.Page(
        render_overview,
        title="Overview",
        icon=":material/dashboard:",
        url_path="overview",
        default=True,
        help="Application overview, dataset summary metrics, target availability, and module guide.",
    ),
    st.Page(
        render_data_upload,
        title="Data Upload & Column Mapping",
        icon=":material/upload_file:",
        url_path="data-upload",
        help="Upload CSV/XLSX/XLS files, pick one Excel worksheet, and confirm canonical column mappings.",
    ),
    st.Page(
        render_data_preprocessing,
        title="Data Preprocessing",
        icon=":material/cleaning_services:",
        url_path="data-preprocessing",
        help="Audit missingness, duplicates, summary statistics, target balance, and pipeline settings.",
    ),
    st.Page(
        render_fraud_detection,
        title="Fraud Detection",
        icon=":material/gpp_maybe:",
        url_path="fraud-detection",
        help="Train supervised fraud models on is_fraud with ROC/PR curves, confusion matrix, and downloads.",
    ),
    st.Page(
        render_credit_default,
        title="Credit Default Prediction",
        icon=":material/account_balance:",
        url_path="credit-default",
        help="Train supervised loan default models on loan_default independently of fraud labels.",
    ),
    st.Page(
        render_anomaly_detection,
        title="Anomaly Detection",
        icon=":material/radar:",
        url_path="anomaly-detection",
        help="Run unsupervised Isolation Forest screening for unusual observations without requiring labels.",
    ),
    st.Page(
        render_model_comparison,
        title="Model Comparison",
        icon=":material/compare_arrows:",
        url_path="model-comparison",
        help="Compare trained classifiers side-by-side on Accuracy, Precision, Recall, F1, ROC-AUC, and PR-AUC.",
    ),
    st.Page(
        render_model_insights,
        title="Model Insights",
        icon=":material/insights:",
        url_path="model-insights",
        help="Inspect feature importance, Logistic Regression coefficients, FP/FN errors, and probability thresholds.",
    ),
    st.Page(
        render_privacy_security,
        title="Privacy & Security",
        icon=":material/privacy_tip:",
        url_path="privacy-security",
        help="Review privacy safeguards, excluded sensitive columns, prototype limitations, and reset session data.",
    ),
]

current_page = st.navigation(pages, position="sidebar", expanded=True)

with st.sidebar:
    st.markdown("**BankShield**")
    st.caption("Banking Risk Intelligence & Predictive Analytics")

    active_df = get_active_dataframe()
    meta = st.session_state.get("file_meta")
    if active_df is not None and meta is not None:
        sheet_line = f"\nWorksheet: `{meta['selected_sheet']}`" if meta.get("selected_sheet") else ""
        st.caption(
            f"Active file: `{meta['file_name']}`{sheet_line}\n"
            f"Shape: {len(active_df):,} rows × {len(active_df.columns):,} cols"
        )
    else:
        st.caption("No dataset loaded yet.")

current_page.run()
