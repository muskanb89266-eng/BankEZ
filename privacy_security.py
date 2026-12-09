"""Privacy, governance safeguards, limitations, and session reset controls."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from utils.security import detect_identifier_columns, detect_protected_columns
from utils.state import get_active_dataframe, reset_all_session_data


def render_privacy_security() -> None:
    """Render the Privacy, Governance & Limitations page."""
    st.title("Privacy, security, and prototype limitations", icon=":material/privacy_tip:")
    st.caption(
        "Review how BankShield handles uploaded datasets in session memory, excludes sensitive fields by default, "
        "and clearly states prototype boundaries."
    )

    st.warning(
        "BankShield is an **educational and analytical prototype**. It does **not** provide production-grade "
        "encryption, secure disk erasure, enterprise access control, or regulatory compliance certification (such as "
        "GDPR, PCI-DSS, or ECOA). **Never upload confidential customer or real banking records to a public Streamlit deployment.**",
        title="Important security & compliance disclaimer",
        icon=":material/gavel:",
    )

    # Active session privacy audit
    active_df = get_active_dataframe()
    with st.container(border=True):
        st.subheader("Active session safeguard audit", icon=":material/verified_user:")
        if active_df is None:
            st.info("No dataset is currently held in `st.session_state`.", icon=":material/info:")
        else:
            id_cols = detect_identifier_columns(active_df, exclude_cols=("is_fraud", "loan_default"))
            prot_cols = detect_protected_columns(active_df)

            c1, c2, c3 = st.columns(3)
            c1.metric("Rows in session memory", f"{len(active_df):,}", border=True, height="stretch")
            c2.metric("Detected identifiers (excluded)", f"{len(id_cols):,}", border=True, height="stretch")
            c3.metric("Detected protected attrs (excluded)", f"{len(prot_cols):,}", border=True, height="stretch")

            audit_rows = []
            for col, reason in id_cols.items():
                audit_rows.append({"Column": col, "Category": "Identifier / Metadata", "Handling": reason})
            for col, reason in prot_cols.items():
                audit_rows.append({"Column": col, "Category": "Protected Characteristic", "Handling": reason})

            if audit_rows:
                st.dataframe(
                    pd.DataFrame(audit_rows),
                    hide_index=True,
                    alt="Columns automatically excluded from model predictors for privacy and fairness",
                )
            else:
                st.caption("No identifier or protected characteristic column names were detected in the active dataset.")

    # Governance safeguards implemented
    with st.container(border=True):
        st.subheader("Implemented data handling safeguards", icon=":material/shield_lock:")
        st.markdown(
            """
            1. **Session-scoped storage only:** Uploaded files are processed in Python session memory (`st.session_state`) and are not persisted to a database.
            2. **Metadata-only logging:** Application logs record file shapes, worksheet counts, and error messages — never raw customer records.
            3. **Default identifier exclusion:** Columns such as `transaction_id`, `customer_id`, `account_id`, emails, phone numbers, and high-cardinality IDs are excluded from predictors by default.
            4. **Protected attribute exclusion:** Demographic fields such as `gender`, `sex`, `religion`, `caste`, `race`, `ethnicity`, and `nationality` are excluded from model training predictors by default.
            5. **Automatic stale-state invalidation:** Uploading a new file, switching an Excel worksheet, or changing column mappings immediately clears previous predictions and trained models.
            """
        )

    # Session reset control
    with st.container(border=True):
        st.subheader("Session data reset", icon=":material/restart_alt:")
        st.markdown(
            "Clear all loaded datasets, Excel buffers, column mappings, preprocessing selections, and trained model outputs from the current Streamlit session."
        )
        if st.button(
            "Clear dataset & reset all session results",
            type="primary",
            icon=":material/delete_forever:",
            key="privacy_reset_all_btn",
        ):
            reset_all_session_data()
            st.success("All session datasets, mappings, and model outputs have been cleared.", icon=":material/check_circle:")
            st.rerun()
