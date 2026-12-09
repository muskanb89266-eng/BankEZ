"""Data Upload, Excel Worksheet Selection, and Flexible Column Mapping module."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from utils.column_mapper import (
    CANONICAL_FIELDS,
    NOT_USED_OPTION,
    apply_column_mapping,
    mapping_signature,
    suggest_column_mappings,
    validate_mapping_selection,
)
from utils.data_loader import (
    DataLoadError,
    get_excel_sheet_names,
    load_dataset_file,
    load_excel_sheet,
)
from utils.state import (
    clear_mapping_and_results,
    clear_model_results,
    reset_all_session_data,
)


def _compute_file_sig(filename: str, raw_bytes: bytes) -> str:
    digest = hashlib.sha256(raw_bytes[:65536]).hexdigest()[:16]
    return f"{filename}:{len(raw_bytes)}:{digest}"


def _activate_loaded_file(filename: str, raw_bytes: bytes, signature: str) -> None:
    ext = Path(filename).suffix.lower()
    if ext in (".xlsx", ".xls"):
        sheets = get_excel_sheet_names(raw_bytes, filename=filename)
        first_sheet = sheets[0]
        df, meta = load_dataset_file(raw_bytes, filename=filename, sheet_name=first_sheet)
        st.session_state["selected_sheet"] = first_sheet
    else:
        df, meta = load_dataset_file(raw_bytes, filename=filename)
        st.session_state["selected_sheet"] = None

    clear_mapping_and_results()
    st.session_state["raw_df"] = df
    st.session_state["file_meta"] = meta
    st.session_state["file_bytes"] = raw_bytes
    st.session_state["file_signature"] = signature
    st.session_state["mapping_suggestions"] = suggest_column_mappings(df)


def _handle_sheet_change() -> None:
    new_sheet = st.session_state.get("excel_sheet_selector")
    raw_bytes = st.session_state.get("file_bytes")
    meta = st.session_state.get("file_meta")
    if not new_sheet or not raw_bytes or not meta:
        return
    if new_sheet == st.session_state.get("selected_sheet"):
        return

    try:
        df = load_excel_sheet(raw_bytes, sheet_name=new_sheet, filename=meta["file_name"])
        clear_mapping_and_results()
        st.session_state["raw_df"] = df
        st.session_state["selected_sheet"] = new_sheet
        updated_meta = dict(meta)
        updated_meta["selected_sheet"] = new_sheet
        updated_meta["row_count"] = int(len(df))
        updated_meta["col_count"] = int(len(df.columns))
        st.session_state["file_meta"] = updated_meta
        st.session_state["mapping_suggestions"] = suggest_column_mappings(df)
        st.session_state["sheet_switch_notice"] = (
            f"Loaded worksheet '{new_sheet}'. Previous column mappings and model results were cleared."
        )
    except DataLoadError as exc:
        st.session_state["sheet_switch_error"] = str(exc)


def _load_sample_file(filename: str) -> None:
    sample_path = Path(__file__).resolve().parent.parent / "data" / filename
    try:
        raw_bytes = sample_path.read_bytes()
        sig = _compute_file_sig(filename, raw_bytes)
        _activate_loaded_file(filename, raw_bytes, sig)
        st.toast(f"Loaded {filename}.", icon=":material/check_circle:")
    except (OSError, DataLoadError) as exc:
        st.error(f"Could not load sample file '{filename}': {exc}", icon=":material/error:")


def render_data_upload() -> None:
    """Render the Data Upload & Column Mapping page."""
    st.title("Data upload and column mapping", icon=":material/upload_file:")
    st.caption(
        "Upload a CSV, XLSX, or XLS banking dataset, choose a single Excel worksheet when applicable, "
        "and confirm how source columns map to canonical BankShield fields."
    )

    # Display transient notices from callbacks
    if st.session_state.get("sheet_switch_notice"):
        st.info(st.session_state.pop("sheet_switch_notice"), icon=":material/swap_horiz:")
    if st.session_state.get("sheet_switch_error"):
        st.error(st.session_state.pop("sheet_switch_error"), title="Worksheet load error", icon=":material/error:")

    # Section 1: File upload & sample dataset loaders
    with st.container(border=True):
        st.subheader("1. Upload dataset or load synthetic sample", icon=":material/folder_open:")
        uploaded_file = st.file_uploader(
            "Upload banking dataset (CSV, XLSX, or XLS)",
            type=["csv", "xlsx", "xls"],
            key="dataset_file_uploader",
            help="Excel workbooks with multiple worksheets allow selecting one worksheet at a time.",
        )

        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
            sig = _compute_file_sig(uploaded_file.name, raw_bytes)
            if sig != st.session_state.get("file_signature"):
                try:
                    _activate_loaded_file(uploaded_file.name, raw_bytes, sig)
                    st.success(
                        f"Loaded '{uploaded_file.name}' successfully. Prior results were cleared.",
                        icon=":material/check_circle:",
                    )
                except DataLoadError as exc:
                    st.error(str(exc), title="File upload error", icon=":material/error:")

        with st.container(horizontal=True, vertical_alignment="center"):
            st.button(
                "Load sample CSV",
                icon=":material/table_view:",
                on_click=_load_sample_file,
                args=("sample_banking_data.csv",),
                key="btn_load_sample_csv",
            )
            st.button(
                "Load multi-sheet sample workbook (XLSX)",
                icon=":material/sheets_rtl:",
                on_click=_load_sample_file,
                args=("sample_banking_workbook.xlsx",),
                key="btn_load_sample_xlsx",
            )
            if st.session_state.get("raw_df") is not None:
                st.button(
                    "Clear dataset",
                    icon=":material/delete_sweep:",
                    type="secondary",
                    on_click=reset_all_session_data,
                    key="btn_clear_dataset",
                )

    raw_df: pd.DataFrame | None = st.session_state.get("raw_df")
    meta = st.session_state.get("file_meta")

    if raw_df is None or meta is None:
        st.info(
            "Upload a CSV/XLSX/XLS file or load one of the synthetic sample datasets above to begin.",
            icon=":material/info:",
        )
        return

    # Section 2: Excel worksheet selector (if workbook) + file metadata
    with st.container(border=True):
        st.subheader("2. Dataset & worksheet details", icon=":material/description:")
        sheet_names = meta.get("sheet_names") or []

        if sheet_names:
            st.markdown(
                f"Detected **{len(sheet_names)} worksheet(s)** in `{meta['file_name']}`: "
                + ", ".join(f"`{s}`" for s in sheet_names)
            )
            current_sheet = st.session_state.get("selected_sheet") or sheet_names[0]
            sheet_idx = sheet_names.index(current_sheet) if current_sheet in sheet_names else 0
            st.selectbox(
                "Select one worksheet to load (changing worksheets clears prior model results)",
                options=sheet_names,
                index=sheet_idx,
                key="excel_sheet_selector",
                on_change=_handle_sheet_change,
            )

        m_cols = st.columns(4)
        m_cols[0].metric("File name", meta["file_name"], border=True, height="stretch")
        m_cols[1].metric(
            "Selected worksheet",
            meta["selected_sheet"] if meta.get("selected_sheet") else "N/A (CSV)",
            border=True,
            height="stretch",
        )
        m_cols[2].metric("Rows loaded", f"{len(raw_df):,}", border=True, height="stretch")
        m_cols[3].metric("Columns loaded", f"{len(raw_df.columns):,}", border=True, height="stretch")

        with st.expander("Preview loaded raw dataset (top 25 rows)", icon=":material/preview:"):
            st.dataframe(
                raw_df.head(25),
                hide_index=True,
                alt=f"Preview of first 25 rows from {meta['file_name']}",
            )

    # Section 3: Flexible Column Mapping
    st.subheader("3. Flexible column mapping", icon=":material/schema:")
    st.markdown(
        "BankShield recognizes common banking column aliases and flags uncertain matches for manual review. "
        "Confirm or adjust each mapping below; uncertain matches are **not** silently accepted."
    )

    suggestions = st.session_state.get("mapping_suggestions") or suggest_column_mappings(raw_df)
    st.session_state["mapping_suggestions"] = suggestions
    suggestion_df = pd.DataFrame(suggestions)

    # Show suggested mapping overview
    with st.expander("View automated alias suggestions & match diagnostics", expanded=True, icon=":material/auto_fix_high:"):
        display_sugg = suggestion_df[
            ["label", "canonical_field", "category", "suggested_column", "match_status", "note"]
        ].rename(
            columns={
                "label": "Field Label",
                "canonical_field": "Canonical Field",
                "category": "Category",
                "suggested_column": "Suggested Source Column",
                "match_status": "Match Status",
                "note": "Details",
            }
        )
        st.dataframe(
            display_sugg,
            hide_index=True,
            alt="Automated column mapping suggestions and match confidence",
        )

    source_options = [NOT_USED_OPTION] + list(raw_df.columns)
    previous_confirmed = st.session_state.get("confirmed_mapping") or {}

    with st.container(border=True):
        st.markdown("**Assign source columns to canonical fields**")
        user_mapping: dict[str, str] = {}

        # Render two-column mapping controls grouped cleanly
        for i in range(0, len(CANONICAL_FIELDS), 2):
            cols = st.columns(2)
            for offset in range(2):
                if i + offset >= len(CANONICAL_FIELDS):
                    continue
                field = CANONICAL_FIELDS[i + offset]
                sugg_row = next(s for s in suggestions if s["canonical_field"] == field.name)
                default_choice = previous_confirmed.get(field.name, sugg_row["suggested_column"])
                if default_choice not in source_options:
                    default_choice = NOT_USED_OPTION

                with cols[offset]:
                    chosen = st.selectbox(
                        f"{field.label} (`{field.name}`)",
                        options=source_options,
                        index=source_options.index(default_choice),
                        key=f"map_select_{field.name}_{st.session_state.get('file_signature')}_{st.session_state.get('selected_sheet')}",
                        help=f"{field.description} Status: {sugg_row['match_status']}",
                    )
                    user_mapping[field.name] = chosen

        keep_unmapped = st.checkbox(
            "Retain unmapped source columns as additional features (identifiers & protected columns remain excluded by default)",
            value=st.session_state.get("keep_unmapped_cols", True),
            key="keep_unmapped_checkbox",
        )

        # Unmatched diagnostics prior to confirm
        assigned_sources = {v for v in user_mapping.values() if v != NOT_USED_OPTION}
        unmatched_canonical = [f.name for f in CANONICAL_FIELDS if user_mapping.get(f.name) == NOT_USED_OPTION]
        unmapped_sources = [c for c in raw_df.columns if c not in assigned_sources]

        diag_col1, diag_col2 = st.columns(2)
        with diag_col1:
            st.caption(
                f"Unmatched canonical fields ({len(unmatched_canonical)}): "
                + (", ".join(f"`{c}`" for c in unmatched_canonical) if unmatched_canonical else "None")
            )
        with diag_col2:
            st.caption(
                f"Unmapped dataset columns ({len(unmapped_sources)}): "
                + (", ".join(f"`{c}`" for c in unmapped_sources) if unmapped_sources else "None")
            )

        validation_errors = validate_mapping_selection(user_mapping)
        if validation_errors:
            for err in validation_errors:
                st.error(err, icon=":material/error:")

        if st.button(
            "Confirm & apply column mapping",
            type="primary",
            icon=":material/check:",
            disabled=bool(validation_errors),
            key="confirm_mapping_btn",
        ):
            new_sig = mapping_signature(user_mapping, keep_unmapped)
            mapping_changed = new_sig != st.session_state.get("mapping_sig")

            mapped_df, report = apply_column_mapping(
                raw_df,
                confirmed_mapping=user_mapping,
                keep_unmapped=keep_unmapped,
            )
            st.session_state["confirmed_mapping"] = dict(user_mapping)
            st.session_state["keep_unmapped_cols"] = keep_unmapped
            st.session_state["mapped_df"] = mapped_df
            st.session_state["mapping_report"] = report
            st.session_state["mapping_sig"] = new_sig
            st.session_state["excluded_predictors"] = None

            if mapping_changed:
                clear_model_results()
                st.success(
                    "Column mapping confirmed and canonical dataset updated. Previous model results were cleared.",
                    icon=":material/check_circle:",
                )
            else:
                st.success("Column mapping confirmed.", icon=":material/check_circle:")

    # Final confirmed mapping summary
    if st.session_state.get("mapping_report") is not None:
        report = st.session_state["mapping_report"]
        active_map = report["active_mapping"]
        with st.container(border=True):
            st.subheader("Confirmed canonical mapping", icon=":material/fact_check:")
            if active_map:
                summary_rows = [
                    {
                        "Canonical Internal Name": canonical,
                        "Source Dataset Column": source,
                    }
                    for canonical, source in active_map.items()
                ]
                st.dataframe(
                    pd.DataFrame(summary_rows),
                    hide_index=True,
                    alt="Final confirmed mapping from source columns to canonical BankShield fields",
                )
            else:
                st.warning("No canonical fields were mapped; all columns are unmapped.", icon=":material/warning:")
