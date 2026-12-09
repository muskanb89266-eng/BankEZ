"""Flexible column mapping with alias recognition and strict safety checks."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

NOT_USED_OPTION = "Not Used"


@dataclass(frozen=True)
class CanonicalField:
    name: str
    label: str
    category: str
    expected_type: str  # "identifier", "datetime", "numeric", "categorical", "binary_target"
    description: str
    aliases: tuple[str, ...]


CANONICAL_FIELDS: tuple[CanonicalField, ...] = (
    CanonicalField(
        name="transaction_id",
        label="Transaction ID",
        category="Identifier",
        expected_type="identifier",
        description="Unique identifier for each transaction (excluded from predictors).",
        aliases=("transaction_id", "txn_id", "trans_id", "tx_id"),
    ),
    CanonicalField(
        name="customer_id",
        label="Customer ID",
        category="Identifier",
        expected_type="identifier",
        description="Unique customer or client identifier (excluded from predictors).",
        aliases=("customer_id", "cust_id", "client_id", "borrower_id", "user_id"),
    ),
    CanonicalField(
        name="account_id",
        label="Account ID",
        category="Identifier",
        expected_type="identifier",
        description="Unique bank or loan account identifier (excluded from predictors).",
        aliases=("account_id", "acct_id", "acc_id", "account_number", "account_no"),
    ),
    CanonicalField(
        name="transaction_date",
        label="Transaction / Origination Date",
        category="Temporal",
        expected_type="datetime",
        description="Date or timestamp of transaction or loan origination.",
        aliases=("transaction_date", "txn_date", "trans_date", "date", "timestamp", "origination_date", "posting_date"),
    ),
    CanonicalField(
        name="transaction_amount",
        label="Transaction Amount",
        category="Transaction Feature",
        expected_type="numeric",
        description="Monetary value of the transaction.",
        aliases=("transaction_amount", "amount", "txn_amount", "trans_amount", "transaction_value", "txn_value"),
    ),
    CanonicalField(
        name="transaction_type",
        label="Transaction Type",
        category="Transaction Feature",
        expected_type="categorical",
        description="Channel or payment method (e.g., POS, Wire, Online Transfer).",
        aliases=("transaction_type", "txn_type", "trans_type", "payment_type", "channel"),
    ),
    CanonicalField(
        name="merchant_category",
        label="Merchant Category",
        category="Transaction Feature",
        expected_type="categorical",
        description="Merchant industry or MCC category.",
        aliases=("merchant_category", "mcc_category", "merchant_type", "category"),
    ),
    CanonicalField(
        name="account_age_days",
        label="Account Age (Days)",
        category="Account Feature",
        expected_type="numeric",
        description="Age or tenure of the account in days.",
        aliases=("account_age_days", "acct_age_days", "account_tenure", "tenure_days"),
    ),
    CanonicalField(
        name="customer_age",
        label="Customer Age",
        category="Customer Feature",
        expected_type="numeric",
        description="Age of the customer in years.",
        aliases=("customer_age", "age", "age_years", "borrower_age", "client_age"),
    ),
    CanonicalField(
        name="annual_income",
        label="Annual Income",
        category="Customer Feature",
        expected_type="numeric",
        description="Reported yearly income or salary.",
        aliases=("annual_income", "income", "yearly_income", "salary", "gross_income"),
    ),
    CanonicalField(
        name="account_balance",
        label="Account Balance",
        category="Account Feature",
        expected_type="numeric",
        description="Current balance in the customer's account.",
        aliases=("account_balance", "balance", "acct_balance", "current_balance"),
    ),
    CanonicalField(
        name="credit_score",
        label="Credit Score",
        category="Credit Feature",
        expected_type="numeric",
        description="Credit bureau score (e.g., CIBIL / FICO / Bureau score).",
        aliases=("credit_score", "cibil_score", "bureau_score", "fico_score"),
    ),
    CanonicalField(
        name="loan_amount",
        label="Loan Amount",
        category="Credit Feature",
        expected_type="numeric",
        description="Principal loan amount requested or funded.",
        aliases=("loan_amount", "principal_amount", "loan_principal", "funded_amount"),
    ),
    CanonicalField(
        name="debt_to_income_ratio",
        label="Debt-to-Income Ratio",
        category="Credit Feature",
        expected_type="numeric",
        description="Ratio of total debt obligations to income.",
        aliases=("debt_to_income_ratio", "dti", "dti_ratio", "debt_income_ratio"),
    ),
    CanonicalField(
        name="employment_status",
        label="Employment Status",
        category="Customer Feature",
        expected_type="categorical",
        description="Employment category (e.g., Full-Time, Self-Employed, Unemployed).",
        aliases=("employment_status", "emp_status", "occupation_status", "job_status"),
    ),
    CanonicalField(
        name="is_fraud",
        label="Fraud Target (is_fraud)",
        category="Supervised Target",
        expected_type="binary_target",
        description="Binary fraud outcome label (0/1, Yes/No, True/False, Fraud/Legitimate).",
        aliases=("is_fraud", "fraud_flag", "fraud_label", "fraud", "fraudulent"),
    ),
    CanonicalField(
        name="loan_default",
        label="Loan Default Target (loan_default)",
        category="Supervised Target",
        expected_type="binary_target",
        description="Binary loan default outcome label (0/1, Yes/No, True/False, Default/Paid).",
        aliases=("loan_default", "default_flag", "default_label", "is_default", "defaulted"),
    ),
)

CANONICAL_FIELD_MAP: dict[str, CanonicalField] = {f.name: f for f in CANONICAL_FIELDS}


def _normalize_token(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _is_type_compatible(series: pd.Series, expected_type: str) -> bool:
    """Check whether a column's values are reasonably compatible with the expected canonical type."""
    non_null = series.dropna()
    if non_null.empty:
        return True  # Cannot rule out by values alone if all missing

    if expected_type == "numeric":
        if pd.api.types.is_bool_dtype(series):
            return False
        if pd.api.types.is_numeric_dtype(series):
            return True
        parsed = pd.to_numeric(non_null.astype(str).str.replace(",", "", regex=False), errors="coerce")
        return float(parsed.notna().mean()) >= 0.7

    if expected_type == "datetime":
        if pd.api.types.is_datetime64_any_dtype(series):
            return True
        if pd.api.types.is_numeric_dtype(series):
            return False
        sample = non_null.astype(str).head(30)
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        return float(parsed.notna().mean()) >= 0.7

    if expected_type == "binary_target":
        unique_count = non_null.nunique()
        return 1 <= unique_count <= 4  # Allow small edge cases or 2 classes with formatting variants

    return True


def suggest_column_mappings(df: pd.DataFrame) -> list[dict[str, Any]]:
    """
    Suggest canonical field mappings based on exact names and known aliases.

    Strictly avoids silently accepting uncertain or incompatible matches.
    """
    norm_to_col: dict[str, str] = {}
    for col in df.columns:
        norm_to_col.setdefault(_normalize_token(col), str(col))

    used_source_cols: set[str] = set()
    suggestions: list[dict[str, Any]] = []

    for field in CANONICAL_FIELDS:
        matched_col: str | None = None
        match_status = "Unmatched"
        confidence = "none"
        note = "No matching column detected; select manually if present."

        # 1. Exact canonical match
        if field.name in norm_to_col and norm_to_col[field.name] not in used_source_cols:
            candidate = norm_to_col[field.name]
            if _is_type_compatible(df[candidate], field.expected_type):
                matched_col = candidate
                match_status = "Exact Match"
                confidence = "high"
                note = "Exact canonical name and compatible values."
            else:
                match_status = "Uncertain / Needs Confirmation"
                confidence = "low"
                note = f"Column '{candidate}' matches name '{field.name}' but values look incompatible with {field.expected_type}."

        # 2. Known alias match
        if matched_col is None and match_status == "Unmatched":
            for alias in field.aliases:
                norm_alias = _normalize_token(alias)
                if norm_alias in norm_to_col and norm_to_col[norm_alias] not in used_source_cols:
                    candidate = norm_to_col[norm_alias]
                    if _is_type_compatible(df[candidate], field.expected_type):
                        matched_col = candidate
                        match_status = "Alias Match"
                        confidence = "high"
                        note = f"Matched known alias '{alias}'."
                    else:
                        match_status = "Uncertain / Needs Confirmation"
                        confidence = "low"
                        note = f"Column '{candidate}' matches alias '{alias}' but values need manual review."
                    break

        # 3. Partial token hint (flagged as uncertain, NEVER auto-selected!)
        if matched_col is None and match_status == "Unmatched":
            field_tokens = set(field.name.split("_")) - {"is", "id", "to", "in"}
            for norm_col, raw_col in norm_to_col.items():
                if raw_col in used_source_cols:
                    continue
                col_tokens = set(norm_col.split("_"))
                overlap = field_tokens & col_tokens
                if overlap and len(overlap) >= max(1, len(field_tokens)):
                    match_status = "Uncertain / Needs Confirmation"
                    confidence = "low"
                    note = f"Possible partial match with '{raw_col}'; not auto-accepted."
                    break

        if matched_col is not None:
            used_source_cols.add(matched_col)

        suggestions.append(
            {
                "canonical_field": field.name,
                "label": field.label,
                "category": field.category,
                "expected_type": field.expected_type,
                "suggested_column": matched_col if matched_col is not None else NOT_USED_OPTION,
                "match_status": match_status,
                "confidence": confidence,
                "note": note,
            }
        )

    return suggestions


def validate_mapping_selection(confirmed_mapping: dict[str, str]) -> list[str]:
    """Ensure no source column is assigned to two different canonical fields."""
    errors: list[str] = []
    seen_sources: dict[str, str] = {}
    for canonical, source in confirmed_mapping.items():
        if not source or source == NOT_USED_OPTION:
            continue
        if source in seen_sources:
            errors.append(
                f"Source column '{source}' is assigned to both '{seen_sources[source]}' and '{canonical}'. "
                "Each dataset column can map to at most one canonical field."
            )
        else:
            seen_sources[source] = canonical
    return errors


def apply_column_mapping(
    df: pd.DataFrame,
    confirmed_mapping: dict[str, str],
    keep_unmapped: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Transform a raw dataframe into canonical internal column names.

    Unmapped columns can optionally be retained under their cleaned names
    (if they don't collide with mapped canonical names).
    """
    errors = validate_mapping_selection(confirmed_mapping)
    if errors:
        raise ValueError(" ".join(errors))

    mapped_data: dict[str, pd.Series] = {}
    used_sources: set[str] = set()
    active_mapping: dict[str, str] = {}
    unmatched_canonical: list[str] = []

    for field in CANONICAL_FIELDS:
        source_col = confirmed_mapping.get(field.name, NOT_USED_OPTION)
        if source_col and source_col != NOT_USED_OPTION and source_col in df.columns:
            mapped_data[field.name] = df[source_col]
            used_sources.add(source_col)
            active_mapping[field.name] = source_col
        else:
            unmatched_canonical.append(field.name)

    unmapped_source_cols = [str(c) for c in df.columns if str(c) not in used_sources]
    retained_extra_cols: list[str] = []

    if keep_unmapped:
        for col in unmapped_source_cols:
            target_col_name = col
            if target_col_name in mapped_data:
                target_col_name = f"extra_{col}"
            mapped_data[target_col_name] = df[col]
            retained_extra_cols.append(target_col_name)

    mapped_df = pd.DataFrame(mapped_data, index=df.index).copy()

    report = {
        "active_mapping": active_mapping,
        "unmatched_canonical": unmatched_canonical,
        "unmapped_source_columns": unmapped_source_cols,
        "retained_extra_columns": retained_extra_cols,
        "keep_unmapped": keep_unmapped,
    }
    return mapped_df, report


def mapping_signature(confirmed_mapping: dict[str, str], keep_unmapped: bool) -> str:
    """Return a deterministic signature hash for detecting mapping changes."""
    payload = {
        "mapping": {k: confirmed_mapping.get(k, NOT_USED_OPTION) for k in sorted(CANONICAL_FIELD_MAP)},
        "keep_unmapped": bool(keep_unmapped),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
