"""
export_report.py
----------------
Risk scoring and Excel report export.

Kept your risk formula and Excel multi-sheet output — these are
exactly what a controller needs to work from.

Improvements
------------
- generate_reason() now includes rarity signals and after-hours
- export adds a "Dedupe" sheet for duplicate pairs
- column order puts risk_band and reason early (reviewers read top-down)
"""

import numpy as np
import pandas as pd


# ── Risk scoring ──────────────────────────────────────────────────────────────
#
# Banding philosophy
# ------------------
# The previous version summed `rule_breach_count * 10`, which gave every
# deterministic rule the same weight and let a high-prevalence weak signal
# (e.g. weekend posting fired on ~36% of lines) push clean entries into
# Medium/High. It also (a) folded data-quality flags such as
# `rule_incomplete_account_mapping` into the same count — so imperfect COA
# coverage inflated risk for every line — and (b) hard-escalated *any*
# duplicate to High while ignoring the graded `duplicate_risk_level` the
# dedupe engine already computes.
#
# This version:
#   1. Weights rules by signal strength (STRONG vs WEAK) instead of a flat x10.
#   2. Routes data-quality flags into a separate `data_quality_issue_count`
#      column that does NOT enter the risk score.
#   3. Consumes `duplicate_risk_level` (high/medium/low) for proportionate
#      escalation, falling back to "treat as high" only when no level is set.
#   4. Hard-escalates a batch-imbalance to High only when the journal's
#      account mapping is complete (otherwise the imbalance is most likely a
#      sign-convention / COA artifact, not a real control failure).
#
# All weights are module-level so they can be tuned per client or, later,
# calibrated against reviewer disposition outcomes.

# Strong deterministic signals — each is individually meaningful.
STRONG_RULES = [
    "rule_same_preparer_approver",   # SoD breach
    "rule_manual_keyword",           # plug / reversal / adjustment language
    "rule_unusual_account_direction",# posted against the account's normal balance
    "rule_large_amount",
    "rule_zero_amount",
    "rule_round_dollar",
    "rule_near_threshold",           # sub-threshold splitting
    "rule_missing_account",          # posting integrity failure
]

# Weak signals — common and benign in isolation; only meaningful in combination.
WEAK_RULES = [
    "rule_weekend_posting",
    "rule_after_hours",
    "rule_short_description",
]

# Data-quality flags — indicate incomplete *input data*, not transaction risk.
# These are surfaced separately and never inflate the risk score.
DATA_QUALITY_RULES = [
    "rule_incomplete_account_mapping",
    "rule_unknown_posting_direction",
    "rule_missing_cost_centre",
    "rule_missing_task",
]

# Point contributions.
RISK_WEIGHTS = {
    "ml_percentile":                 45,   # multiplied by the 0..1 percentile
    "strong_rule":                   16,   # per strong rule fired
    "weak_rule":                      4,   # per weak rule fired
    "batch_unbalanced":              40,
    "accounting_equation_unbalanced":25,
    "complex_structure":              8,
    "high_risk_pair":                30,
    "rare_pair":                     12,
    "unknown_pair":                   6,
    "duplicate_high":                45,
    "duplicate_medium":              22,
    "duplicate_low":                  8,
}

MEDIUM_THRESHOLD = 45
HIGH_THRESHOLD   = 80


def assign_risk_band(df: pd.DataFrame) -> pd.DataFrame:
    """
    Combine the ML anomaly percentile, weighted deterministic rules, journal
    structure controls, and the graded duplicate level into a risk band.

    Adds columns
    ------------
    risk_score               : numeric blended score
    risk_band                : Low / Medium / High
    data_quality_issue_count : count of data-quality flags (NOT risk)
    data_quality_flags       : pipe-separated names of fired data-quality flags
    """
    out = df.copy()

    def _flag(col: str) -> pd.Series:
        if col in out.columns:
            return out[col].fillna(False).astype(bool).astype(int)
        return pd.Series(0, index=out.index)

    n = len(out)
    ml_pct = out["ml_anomaly_percentile"].fillna(0.0) if "ml_anomaly_percentile" in out.columns \
        else pd.Series(0.0, index=out.index)

    # ── Weighted deterministic rule contributions ────────────────────────────
    strong_hits = sum(_flag(c) for c in STRONG_RULES) if STRONG_RULES else pd.Series(0, index=out.index)
    weak_hits   = sum(_flag(c) for c in WEAK_RULES)   if WEAK_RULES   else pd.Series(0, index=out.index)

    # ── Graded duplicate contribution ────────────────────────────────────────
    # Prefer the dedupe engine's duplicate_risk_level. If the level is missing
    # but duplicate_flag is set, fall back to the conservative "high" weight.
    if "duplicate_risk_level" in out.columns:
        lvl = out["duplicate_risk_level"].fillna("").astype(str).str.lower()
    else:
        lvl = pd.Series("", index=out.index)
    dup_flag = _flag("duplicate_flag")
    lvl = lvl.where(lvl.ne(""), other=np.where(dup_flag.eq(1), "high", ""))

    dup_points = pd.Series(0, index=out.index)
    dup_points = dup_points.mask(lvl.eq("high"),   RISK_WEIGHTS["duplicate_high"])
    dup_points = dup_points.mask(lvl.eq("medium"), RISK_WEIGHTS["duplicate_medium"])
    dup_points = dup_points.mask(lvl.eq("low"),    RISK_WEIGHTS["duplicate_low"])

    out["risk_score"] = (
        ml_pct * RISK_WEIGHTS["ml_percentile"]
        + strong_hits * RISK_WEIGHTS["strong_rule"]
        + weak_hits   * RISK_WEIGHTS["weak_rule"]
        + dup_points
        + _flag("rule_batch_unbalanced")               * RISK_WEIGHTS["batch_unbalanced"]
        + _flag("rule_accounting_equation_unbalanced") * RISK_WEIGHTS["accounting_equation_unbalanced"]
        + _flag("rule_complex_journal_structure")      * RISK_WEIGHTS["complex_structure"]
        + _flag("rule_high_risk_journal_pair")         * RISK_WEIGHTS["high_risk_pair"]
        + _flag("rule_rare_journal_pair")              * RISK_WEIGHTS["rare_pair"]
        + _flag("rule_unknown_journal_pair")           * RISK_WEIGHTS["unknown_pair"]
    ).astype(float)

    out["risk_band"] = "Low"
    out.loc[out["risk_score"] >= MEDIUM_THRESHOLD, "risk_band"] = "Medium"
    out.loc[out["risk_score"] >= HIGH_THRESHOLD,   "risk_band"] = "High"

    # ── Escalation overrides (proportionate, not blanket) ─────────────────────
    # High-risk duplicates and confirmed high-risk pairs always reach High.
    out.loc[lvl.eq("high"), "risk_band"] = "High"
    out.loc[_flag("rule_high_risk_journal_pair").eq(1), "risk_band"] = "High"

    # Batch imbalance escalates to High only when mapping is complete; an
    # imbalance under incomplete mapping is most likely a COA/sign artifact.
    if "rule_batch_unbalanced" in out.columns:
        mapping_complete = (
            out["batch_mapping_missing_count"].fillna(0).eq(0)
            if "batch_mapping_missing_count" in out.columns
            else pd.Series(True, index=out.index)
        )
        real_imbalance = out["rule_batch_unbalanced"].fillna(False).astype(bool) & mapping_complete
        out.loc[real_imbalance, "risk_band"] = "High"

    # Medium-risk duplicates reach at least Medium.
    medium_dup = lvl.eq("medium") & out["risk_band"].eq("Low")
    out.loc[medium_dup, "risk_band"] = "Medium"

    # ── Data-quality surfaced separately (does not affect risk_score) ─────────
    dq_present = [c for c in DATA_QUALITY_RULES if c in out.columns]
    if dq_present:
        out["data_quality_issue_count"] = sum(_flag(c) for c in dq_present)
        out["data_quality_flags"] = [
            "|".join(c for c in dq_present if bool(row.get(c)))
            for _, row in out[dq_present].iterrows()
        ]
    else:
        out["data_quality_issue_count"] = 0
        out["data_quality_flags"] = ""

    return out


# ── Human-readable reason ─────────────────────────────────────────────────────

def generate_reason(row) -> str:
    reasons = []

    if row.get("duplicate_flag"):
        reasons.append(f"Possible duplicate. {row.get('duplicate_reason', '')}")

    if row.get("rule_batch_unbalanced"):
        reasons.append(f"Journal batch is not balanced; debit-credit difference is {row.get('batch_balance_diff', 0):,.2f}.")

    if row.get("rule_accounting_equation_unbalanced"):
        reasons.append(f"Accounting equation movement check does not balance; difference is {row.get('batch_equation_diff', 0):,.2f}.")

    if row.get("rule_complex_journal_structure"):
        reasons.append(f"Complex journal structure ({row.get('journal_structure_type', '')}) with multiple debit/credit GL relationships.")

    if row.get("rule_high_risk_journal_pair"):
        expl = row.get("known_pair_explanation", "") or "High-risk debit-credit GL pair pattern."
        reasons.append(str(expl))

    if row.get("rule_rare_journal_pair"):
        reasons.append("Rare debit-credit GL pair compared with the baseline journal population.")

    if row.get("rule_unknown_journal_pair"):
        reasons.append("Debit-credit GL pair is not in the routine business dictionary / baseline pattern library.")

    if row.get("rule_unknown_posting_direction"):
        reasons.append("Posting direction could not be reliably inferred from amount sign and account mapping.")

    if row.get("rule_incomplete_account_mapping"):
        reasons.append("GL account is missing account type / normal balance mapping.")

    if row.get("rule_large_amount"):
        reasons.append("Large amount transaction.")

    if row.get("rule_weekend_posting") or row.get("is_weekend"):
        reasons.append("Posted on weekend.")

    if row.get("rule_after_hours") or row.get("is_after_hours"):
        reasons.append("Posted outside business hours.")

    if row.get("rule_same_preparer_approver") or row.get("is_same_user_approve"):
        reasons.append("Same person prepared and approved.")

    if row.get("rule_manual_keyword"):
        reasons.append("Description contains high-risk keyword.")

    if row.get("is_round_dollar") or row.get("rule_round_dollar"):
        reasons.append("Round-dollar manual entry at or above threshold.")

    if row.get("is_near_threshold") or row.get("rule_near_threshold"):
        reasons.append("Amount just below an approval threshold.")

    zscore = row.get("log_amount_zscore", row.get("amount_zscore_by_account", 0)) or 0
    if abs(zscore) >= 3:
        reasons.append(
            f"Amount is {abs(zscore):.1f}σ from this account's historical pattern."
        )

    if row.get("supplier_gl_rarity", 0) > 0.9:
        reasons.append("Unusual GL account for this supplier.")

    if row.get("supplier_cc_rarity", 0) > 0.9:
        reasons.append("Unusual cost centre for this supplier.")

    # Substance / three-way match failures
    sub_flags = str(row.get("substance_flags", "") or "")
    if "NO_PO_MATCH" in sub_flags:
        reasons.append("No matching purchase order found for this invoice.")
    if "PO_AFTER_INVOICE" in sub_flags:
        reasons.append("Purchase order was raised AFTER the invoice date — retroactive PO risk.")
    if "PO_AMOUNT_MISMATCH" in sub_flags:
        dev = row.get("po_amount_deviation", 0) or 0
        reasons.append(f"Invoice amount deviates {dev*100:.1f}% from matched PO amount.")
    if "NO_GRN_FOUND" in sub_flags:
        reasons.append("No goods receipt or service confirmation found for this invoice.")
    if "VENDOR_NOT_APPROVED" in sub_flags:
        reasons.append("Supplier is not on the approved vendor list.")
    if "TASK_OVER_BUDGET" in sub_flags:
        reasons.append("Task/project code is over or near budget — potential misallocation.")

    if row.get("supplier_anomaly_flag"):
        detail = row.get("supplier_anomaly_detail", "")
        reasons.append(f"Unusual amount for this specific supplier. {detail}")

    if row.get("benford_gl_flagged"):
        reasons.append(
            "This GL account's amount distribution deviates from Benford's Law — "
            "the population may contain manipulated entries."
        )

    if not reasons:
        reasons.append(
            "ML model flagged elevated anomaly score based on combined transaction pattern."
        )

    return " ".join(reasons)


# ── Excel export ──────────────────────────────────────────────────────────────

_REVIEW_COLS = [
    "risk_band", "risk_score", "risk_reason",
    "entry_id", "journal_id", "journal_line_id",
    "posting_date", "period",
    "account_code", "account_name", "cost_centre", "task_code",
    "supplier_name", "invoice_number", "description", "amount",
    "account_type", "normal_balance", "posting_direction",
    "standard_debit_amount", "standard_credit_amount",
    "prepared_by", "approved_by", "source_system", "je_type",
    "duplicate_flag", "duplicate_risk_level", "duplicate_reason",
    "duplicate_strategy", "duplicate_group_id", "duplicate_match_entry_ids",
    "rule_breach_count", "risk_rule_breach_count",
    "data_quality_issue_count", "data_quality_flags",
    "batch_debit_total", "batch_credit_total", "batch_balance_diff",
    "batch_equation_left", "batch_equation_right", "batch_equation_diff",
    "journal_structure_type", "debit_gl_count", "credit_gl_count",
    "journal_pair_count", "journal_pair_signature",
    "journal_pair_rarity_max", "journal_pair_unknown_count",
    "known_business_category", "known_pair_risk_level", "known_pair_explanation",
    "ml_anomaly_score", "ml_anomaly_rank",
    "log_amount_zscore", "supplier_gl_rarity", "supplier_cc_rarity",
    # ── Substance / three-way match ───────────────────────────────────────────
    "substance_risk",          # high / medium / low / unchecked
    "substance_score",         # 0–6
    "substance_flags",         # pipe-separated list of failed checks
    "po_match_found",
    "po_amount_deviation",
    "po_date_before_inv",
    "grn_match_found",
    "vendor_approved",
    "task_budget_ok",
    # ── Reviewer disposition (filled in by auditor) ───────────────────────────
    "reviewer_disposition",   # TP / FP / Resolved / Escalated / Pending
    "reviewer_notes",
    "review_date",
]

# Valid disposition values — used as Excel dropdown
_DISPOSITION_OPTIONS = ["", "TP", "FP", "Resolved", "Escalated", "Pending"]

# Disposition column formatting
_DISPOSITION_COL_WIDTH = 18
_NOTES_COL_WIDTH       = 40


def _add_disposition_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add empty disposition columns for auditor to fill in."""
    out = df.copy()
    out["reviewer_disposition"] = ""
    out["reviewer_notes"]       = ""
    out["review_date"]          = ""
    return out


def _format_worksheet(ws, df: pd.DataFrame, sheet_name: str) -> None:
    """
    Apply formatting to a worksheet:
      - Header row: bold, coloured background
      - Risk band column: colour-coded cells (Red / Orange / Yellow)
      - Disposition column: dropdown validation
      - Column widths auto-fitted
      - Freeze top row
    """
    from openpyxl.styles import (
        PatternFill, Font, Alignment, Border, Side
    )
    from openpyxl.formatting.rule import CellIsRule
    from openpyxl.worksheet.datavalidation import DataValidation
    from openpyxl.utils import get_column_letter

    # ── Colours ───────────────────────────────────────────────────────────────
    HEADER_FILL  = PatternFill("solid", fgColor="1F3864")   # dark navy
    HIGH_FILL    = PatternFill("solid", fgColor="FFCCCC")   # light red
    MED_FILL     = PatternFill("solid", fgColor="FFE5CC")   # light orange
    LOW_FILL     = PatternFill("solid", fgColor="FFFFCC")   # light yellow
    DISP_FILL    = PatternFill("solid", fgColor="EBF3FF")   # light blue
    HEADER_FONT  = Font(bold=True, color="FFFFFF", size=10)
    NORMAL_FONT  = Font(size=10)
    THIN_BORDER  = Border(
        bottom=Side(style="thin", color="DDDDDD")
    )

    cols = list(df.columns)

    # ── Header row ────────────────────────────────────────────────────────────
    for cell in ws[1]:
        cell.fill      = HEADER_FILL
        cell.font      = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)

    ws.row_dimensions[1].height = 32

    # ── Data rows ─────────────────────────────────────────────────────────────
    risk_col_idx = cols.index("risk_band") + 1 if "risk_band" in cols else None
    disp_col_idx = cols.index("reviewer_disposition") + 1 if "reviewer_disposition" in cols else None
    note_col_idx = cols.index("reviewer_notes") + 1 if "reviewer_notes" in cols else None
    date_col_idx = cols.index("review_date") + 1 if "review_date" in cols else None

    for row_idx, row in enumerate(ws.iter_rows(min_row=2), start=2):
        for cell in row:
            cell.font      = NORMAL_FONT
            cell.border    = THIN_BORDER
            cell.alignment = Alignment(vertical="center")

        # Risk band colouring
        if risk_col_idx:
            risk_cell = ws.cell(row=row_idx, column=risk_col_idx)
            if risk_cell.value == "High":
                risk_cell.fill = HIGH_FILL
                risk_cell.font = Font(bold=True, color="CC0000", size=10)
            elif risk_cell.value == "Medium":
                risk_cell.fill = MED_FILL
                risk_cell.font = Font(bold=True, color="CC6600", size=10)
            elif risk_cell.value == "Low":
                risk_cell.fill = LOW_FILL

        # Disposition column highlight
        for col_idx in [disp_col_idx, note_col_idx, date_col_idx]:
            if col_idx:
                ws.cell(row=row_idx, column=col_idx).fill = DISP_FILL

    # ── Dropdown for reviewer_disposition ─────────────────────────────────────
    if disp_col_idx and ws.max_row >= 2:
        col_letter = get_column_letter(disp_col_idx)
        dv = DataValidation(
            type="list",
            formula1=f'"{",".join(_DISPOSITION_OPTIONS[1:])}"',
            allow_blank=True,
            showDropDown=False,
            showErrorMessage=True,
            errorTitle="Invalid value",
            error="Please select: TP, FP, Resolved, Escalated, or Pending",
        )
        dv.sqref = f"{col_letter}2:{col_letter}{ws.max_row}"
        ws.add_data_validation(dv)

    # ── Column widths ─────────────────────────────────────────────────────────
    col_widths = {
        "risk_band":            12,
        "risk_reason":          45,
        "risk_score":           10,
        "entry_id":             10,
        "journal_id":           14,
        "journal_line_id":      10,
        "posting_date":         14,
        "period":               10,
        "account_code":         14,
        "account_name":         22,
        "cost_centre":          14,
        "task_code":            12,
        "supplier_name":        24,
        "invoice_number":       16,
        "description":          30,
        "amount":               14,
        "account_type":         14,
        "normal_balance":       14,
        "posting_direction":    16,
        "journal_structure_type": 18,
        "journal_pair_signature": 32,
        "known_business_category": 24,
        "known_pair_explanation": 42,
        "prepared_by":          14,
        "approved_by":          14,
        "duplicate_flag":       12,
        "duplicate_reason":     34,
        "duplicate_strategy":   18,
        "duplicate_group_id":   18,
        "duplicate_match_entry_ids": 22,
        "ml_anomaly_score":     14,
        "ml_anomaly_rank":      12,
        "reviewer_disposition": _DISPOSITION_COL_WIDTH,
        "reviewer_notes":       _NOTES_COL_WIDTH,
        "review_date":          14,
    }
    for col_idx, col_name in enumerate(cols, start=1):
        width = col_widths.get(col_name, 14)
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    # ── Freeze top row ────────────────────────────────────────────────────────
    ws.freeze_panes = "A2"

    # ── Auto-filter ───────────────────────────────────────────────────────────
    ws.auto_filter.ref = ws.dimensions


def export_review_report(df: pd.DataFrame, output_path: str) -> None:
    """
    Export a multi-sheet Excel review report with formatting and dropdowns.

    Sheets
    ------
    High Risk    : High risk entries — primary review queue
    Medium Risk  : Medium risk entries
    All Results  : Complete flagged population
    Duplicates   : Duplicate pairs
    Disposition  : Empty template for tracking completed reviews
                   (import back to train the supervised re-ranker later)
    """
    df = assign_risk_band(df)
    df["risk_reason"] = df.apply(generate_reason, axis=1)
    df = _add_disposition_columns(df)

    cols = [c for c in _REVIEW_COLS if c in df.columns]

    high   = df[df["risk_band"] == "High"][cols]
    medium = df[df["risk_band"] == "Medium"][cols]
    all_r  = df[cols]

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        # Main sheets
        high.to_excel(writer,   sheet_name="High Risk",   index=False)
        medium.to_excel(writer, sheet_name="Medium Risk", index=False)
        all_r.to_excel(writer,  sheet_name="All Results", index=False)

        # Duplicates sheet
        if "duplicate_flag" in df.columns:
            dupes = df[df["duplicate_flag"]][cols]
            if not dupes.empty:
                dupes.to_excel(writer, sheet_name="Duplicates", index=False)

        # Disposition tracking sheet — blank template for auditor
        # This sheet feeds future supervised model training
        disp_cols = [
            "entry_id", "journal_id", "posting_date",
            "account_code", "cost_centre", "supplier_name",
            "amount", "risk_band", "risk_reason",
            "reviewer_disposition", "reviewer_notes", "review_date",
        ]
        disp_df = df[[c for c in disp_cols if c in df.columns]]
        disp_df = disp_df[disp_df["risk_band"].isin(["High", "Medium"])]
        disp_df.to_excel(writer, sheet_name="Disposition Tracker", index=False)

        # Apply formatting to all sheets
        wb = writer.book
        sheet_data = {
            "High Risk":           (wb["High Risk"],           high),
            "Medium Risk":         (wb["Medium Risk"],         medium),
            "All Results":         (wb["All Results"],         all_r),
            "Disposition Tracker": (wb["Disposition Tracker"], disp_df),
        }
        if "Duplicates" in wb.sheetnames:
            sheet_data["Duplicates"] = (
                wb["Duplicates"],
                df[df["duplicate_flag"]][cols]
            )

        for sheet_name, (ws, sheet_df) in sheet_data.items():
            _format_worksheet(ws, sheet_df, sheet_name)

        # Tab colours
        wb["High Risk"].sheet_properties.tabColor           = "CC0000"
        wb["Medium Risk"].sheet_properties.tabColor         = "FF6600"
        wb["All Results"].sheet_properties.tabColor         = "1F3864"
        wb["Disposition Tracker"].sheet_properties.tabColor = "0070C0"

    print(f"Report exported → {output_path}")
    print(f"  High: {len(high)}  Medium: {len(medium)}  "
          f"Disposition tracker: {len(disp_df)} rows")
