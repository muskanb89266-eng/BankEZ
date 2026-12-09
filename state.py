"""Centralized Streamlit session state initialization and stale-result invalidation."""

from __future__ import annotations

import streamlit as st

MODEL_RESULT_KEYS = (
    "fraud_results",
    "default_results",
    "anomaly_results",
)

MAPPING_AND_DATA_KEYS = (
    "raw_df",
    "mapped_df",
    "file_meta",
    "file_bytes",
    "file_signature",
    "selected_sheet",
    "mapping_suggestions",
    "confirmed_mapping",
    "mapping_report",
    "mapping_sig",
    "keep_unmapped_cols",
    "excluded_predictors",
    "scaler_type",
    "duplicates_removed_count",
)


def init_session_state() -> None:
    """Initialize all BankShield session state keys safely."""
    defaults = {
        "raw_df": None,
        "mapped_df": None,
        "file_meta": None,
        "file_bytes": None,
        "file_signature": None,
        "selected_sheet": None,
        "mapping_suggestions": None,
        "confirmed_mapping": None,
        "mapping_report": None,
        "mapping_sig": None,
        "keep_unmapped_cols": True,
        "excluded_predictors": None,
        "scaler_type": "standard",
        "duplicates_removed_count": 0,
        "fraud_results": None,
        "default_results": None,
        "anomaly_results": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def clear_model_results() -> None:
    """Clear all trained supervised models and anomaly screening outputs."""
    for key in MODEL_RESULT_KEYS:
        st.session_state[key] = None


def clear_mapping_and_results() -> None:
    """Clear column mapping state and all dependent model results."""
    st.session_state["mapped_df"] = None
    st.session_state["mapping_suggestions"] = None
    st.session_state["confirmed_mapping"] = None
    st.session_state["mapping_report"] = None
    st.session_state["mapping_sig"] = None
    st.session_state["excluded_predictors"] = None
    st.session_state["duplicates_removed_count"] = 0
    clear_model_results()


def reset_all_session_data() -> None:
    """Clear uploaded dataset, mappings, preprocessing settings, and all model results."""
    for key in MAPPING_AND_DATA_KEYS:
        if key == "keep_unmapped_cols":
            st.session_state[key] = True
        elif key == "scaler_type":
            st.session_state[key] = "standard"
        elif key == "duplicates_removed_count":
            st.session_state[key] = 0
        else:
            st.session_state[key] = None
    clear_model_results()


def get_active_dataframe():
    """Return the mapped canonical DataFrame if confirmed, else the raw DataFrame."""
    if st.session_state.get("mapped_df") is not None:
        return st.session_state["mapped_df"]
    return st.session_state.get("raw_df")
