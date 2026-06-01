"""
clean_gl.py
-----------
Raw GL data ingestion and standardisation.

Handles the messy reality of client data exports:
  - Column names with spaces, mixed case, special characters
  - Amount fields with $, commas, brackets for negatives
  - Supplier names with PTY LTD / LIMITED variants
  - Alternative column names from Oracle EBS, MYOB, Xero, Pronto
  - Missing columns that the pipeline expects

Run FIRST before any feature engineering or detection.

Improvements over original:
  - Regex-based suffix stripping (safe for mid-word matches)
  - Column alias mapping for common ERP export formats
  - Typed defaults per column (not "" for dates/amounts)
  - posting_time defaults to "12:00" so time_flags never crashes
"""

import re
import pandas as pd


def normalize_invoice_number(value) -> str:
    """Normalize invoice numbers for matching while keeping source value intact."""
    if pd.isna(value):
        return ""
    s = re.sub(r"[^A-Z0-9]", "", str(value).upper().strip())
    if s.isdigit():
        s = s.lstrip("0") or "0"
    return s


def parse_mixed_date(series: pd.Series) -> pd.Series:
    """
    Parse common ERP dates robustly.

    Prefer ISO / unambiguous parsing first, then retry unresolved values with
    dayfirst=True for AU/UK exports such as 15/04/2026. This avoids the
    pandas edge case where a mixed ISO + AU-date column loses many ISO rows.
    """
    parsed = pd.to_datetime(series, errors="coerce", format="mixed")
    missing = parsed.isna() & series.notna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(
            series.loc[missing], errors="coerce", dayfirst=True, format="mixed"
        )
    return parsed


# ── Column name standardisation ───────────────────────────────────────────────

def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [
        re.sub(r"_+", "_",
               re.sub(r"[^a-zA-Z0-9]+", "_", str(col).strip().lower())
        ).strip("_")
        for col in df.columns
    ]
    return df


# ── Column aliases (Oracle EBS / MYOB / Xero / Pronto) ───────────────────────

_COLUMN_ALIASES: dict[str, str] = {
    "je_header_id":      "journal_id",
    "je_line_num":       "journal_line_id",
    "gl_date":           "posting_date",
    "entered_date":      "posting_date",
    "transaction_date":  "posting_date",
    "gl_time":           "posting_time",
    "account":           "account_code",
    "natural_account":   "account_code",
    "gl_account":        "account_code",
    "cc":                "cost_centre",
    "department":        "cost_centre",
    "cost_center":       "cost_centre",
    "project":           "task_code",
    "task":              "task_code",
    "vendor":            "supplier_name",
    "vendor_name":       "supplier_name",
    "payee":             "supplier_name",
    "vendor_id":         "supplier_id",
    "invoice":           "invoice_number",
    "invoice_no":        "invoice_number",
    "invoice_num":       "invoice_number",
    "invoice_number":    "invoice_number",
    "inv_num":           "invoice_number",
    "entered_by":        "prepared_by",
    "created_by":        "prepared_by",
    "user_name":         "prepared_by",
    "category":          "je_type",
    "journal_source":    "source_system",
}


def apply_column_aliases(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        col: _COLUMN_ALIASES[col]
        for col in df.columns
        if col in _COLUMN_ALIASES and _COLUMN_ALIASES[col] not in df.columns
    }
    return df.rename(columns=rename_map)


# ── Amount parsing ────────────────────────────────────────────────────────────

def clean_amount(value) -> float:
    """
    Handles: $1,000  |  1,000.00  |  (1,000)  |  -1000  |  1 000
    """
    if pd.isna(value):
        return 0.0
    s = str(value).strip().replace(",", "").replace("$", "").replace(" ", "")
    negative = s.startswith("(") and s.endswith(")")
    s = s.replace("(", "").replace(")", "")
    try:
        result = float(s)
        return -result if negative else result
    except ValueError:
        return 0.0


# ── Text cleaning ─────────────────────────────────────────────────────────────

def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


# ── Supplier name normalisation ───────────────────────────────────────────────

# Regex strips legal suffixes at end of string only — safe for mid-word
_SUFFIX_RE = re.compile(
    r"(\s+(PTY[\.\s]+LIMITED|PTY[\.\s]+LTD\.?|PROPRIETARY\s+LIMITED"
    r"|LIMITED|LTD\.?|INC\.?|CORP\.?|CO\.?))$",
    flags=re.IGNORECASE,
)


def normalize_supplier_name(value) -> str:
    """
    'Acme Pty Ltd'   → 'ACME'
    'Acme Pty. Ltd.' → 'ACME'
    'Acme Limited'   → 'ACME'

    Uses regex so 'Britltd' stays 'BRITLTD' (not 'BRIT').
    """
    value = clean_text(value)
    value = _SUFFIX_RE.sub("", value)
    value = re.sub(r"[.,]", "", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


# ── Required columns with typed defaults ──────────────────────────────────────

_REQUIRED_COLUMNS: dict[str, object] = {
    "journal_id":      "",
    "journal_line_id": "",
    "posting_date":    pd.NaT,
    "posting_time":    "12:00",    # time_flags needs this; default = midday
    "period":          "",
    "account_code":    "",
    "account_name":    "",
    "cost_centre":     "",
    "task_code":       "",
    "supplier_id":     "",
    "supplier_name":   "",
    "invoice_number":  "",
    "invoice_date":    pd.NaT,
    "description":     "",
    "amount":          0.0,
    "debit_credit":    "",
    "je_type":         "AP",
    "prepared_by":     "",
    "approved_by":     "",
    "source_system":   "",
    "account_type":    "",
    "normal_balance":  "",
}


def ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, default in _REQUIRED_COLUMNS.items():
        if col not in df.columns:
            df[col] = default
    return df


# ── Master clean function ─────────────────────────────────────────────────────

def clean_gl_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full ingestion and cleaning pipeline.

    Steps:
      1. Standardise column names → snake_case
      2. Apply ERP column aliases
      3. Add missing required columns (typed defaults)
      4. Parse dates and amounts
      5. Clean text fields
      6. Normalise supplier names
      7. Add derived helpers (amount_abs, entry_id)
    """
    df = standardize_column_names(df)
    df = apply_column_aliases(df)
    df = ensure_required_columns(df)

    df["posting_date"] = parse_mixed_date(df["posting_date"])
    df["invoice_date"] = parse_mixed_date(df["invoice_date"])
    df["amount"]       = df["amount"].apply(clean_amount)
    df["amount_abs"]   = df["amount"].abs()

    text_cols = [
        "journal_id", "journal_line_id", "period",
        "account_code", "account_name", "cost_centre", "task_code",
        "supplier_id", "supplier_name", "invoice_number",
        "description", "debit_credit", "je_type",
        "prepared_by", "approved_by", "source_system",
        "account_type", "normal_balance",
    ]
    for col in text_cols:
        df[col] = df[col].apply(clean_text)

    df["normalized_supplier_name"] = df["supplier_name"].apply(normalize_supplier_name)
    df["invoice_number_norm"] = df["invoice_number"].apply(normalize_invoice_number)

    df = df.reset_index(drop=True)
    df["entry_id"] = df.index + 1
    return df
