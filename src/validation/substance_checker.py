"""
substance_checker.py
--------------------
Economic substance validation — verifying that GL journal entries
represent real underlying business activity.

The core question
-----------------
Duplicate detection asks: "Is this entry a copy of another entry?"
Substance checking asks:  "Does this entry represent something real?"

A transaction can pass all duplicate checks and still be fictitious:
  - Invoice from a ghost vendor (no real service delivered)
  - Invoice for a service that was never accepted/signed off
  - PO raised and immediately matched to a fabricated invoice
  - Personal expense disguised as a business expense

Three-way matching
------------------
A genuine arms-length transaction leaves three independent traces:

  1. Purchase Order (PO)
     Created BEFORE the purchase, by someone with budget authority.
     Represents intent and authorisation.

  2. Goods Receipt Note (GRN) / Service Confirmation
     Created AFTER delivery, by the person who received it.
     Represents economic reality — something actually arrived.

  3. Vendor Invoice + GL Journal Entry
     The supplier's claim and the financial recording.

When all three exist, match on amount (within tolerance), and follow
correct chronological order (PO → GRN → Invoice), the transaction
has strong evidence of economic substance.

Substance score
---------------
Each JE gets a score 0–6 based on how many checks it passes:

  +1  PO exists for this supplier/amount
  +1  PO amount matches invoice within tolerance
  +1  PO date precedes invoice date (correct order)
  +1  GRN / service confirmation exists
  +1  Vendor is on the approved vendor list
  +1  Task/project code is active and has remaining budget

Score 0–2 → HIGH substance risk
Score 3–4 → MEDIUM substance risk
Score 5–6 → LOW substance risk (well-documented transaction)

Input data required
-------------------
These are OPTIONAL supplementary files — the pipeline runs without
them, but the substance checks activate when they're provided.

  data/raw/po_register.csv      — purchase orders
  data/raw/grn_log.csv          — goods receipt / service confirmation log
  data/raw/approved_vendors.csv — approved vendor master
  data/raw/budget_tracker.csv   — task/project budget status

Minimum viable check (if you only have one file)
-------------------------------------------------
Just the PO register is enough to add significant value:
  - No PO match → immediate flag
  - Amount deviation from PO → flag
  - Invoice before PO → flag

These three rules alone catch the majority of fictitious invoice schemes.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger("anor.substance")

# Tolerances
AMOUNT_TOLERANCE_PCT = 0.05   # 5% — allows for FX, rounding, partial deliveries
DATE_SLACK_DAYS      = 3      # PO can be raised up to 3 days after invoice (retroactive PO)
BUDGET_BUFFER_PCT    = 0.10   # flag if remaining budget < 10% of task total


class SubstanceChecker:
    """
    Validates economic substance of GL journal entries using supplementary
    data from procurement, operations, and vendor management systems.

    Usage
    -----
        checker = SubstanceChecker()
        checker.load_po_register("data/raw/po_register.csv")
        checker.load_grn_log("data/raw/grn_log.csv")
        checker.load_approved_vendors("data/raw/approved_vendors.csv")
        checker.load_budget_tracker("data/raw/budget_tracker.csv")

        df = checker.check(gl_df)
        # Adds: substance_score, substance_risk, substance_flags columns
    """

    def __init__(
        self,
        amount_tolerance: float = AMOUNT_TOLERANCE_PCT,
        date_slack_days:  int   = DATE_SLACK_DAYS,
    ):
        self.amount_tolerance = amount_tolerance
        self.date_slack_days  = date_slack_days

        self._po_df       : pd.DataFrame | None = None
        self._grn_df      : pd.DataFrame | None = None
        self._vendor_df   : pd.DataFrame | None = None
        self._budget_df   : pd.DataFrame | None = None

    # ── Data loaders ──────────────────────────────────────────────────────────

    def load_po_register(self, path: str) -> "SubstanceChecker":
        """
        Expected columns (flexible — we map common aliases):
          po_number, supplier_id or supplier_name, po_amount, po_date,
          account_code (optional), task_code (optional)
        """
        df = self._read(path)
        df = self._standardise(df, {
            "po_no":       "po_number",
            "order_no":    "po_number",
            "order_number":"po_number",
            "vendor":      "supplier_name",
            "vendor_name": "supplier_name",
            "total":       "po_amount",
            "amount":      "po_amount",
            "order_date":  "po_date",
            "date":        "po_date",
        })
        df["po_date"]   = pd.to_datetime(df.get("po_date"),   errors="coerce")
        df["po_amount"] = pd.to_numeric(df.get("po_amount"),  errors="coerce")
        self._po_df = df
        log.info("SubstanceChecker: loaded %d PO records", len(df))
        return self

    def load_grn_log(self, path: str) -> "SubstanceChecker":
        """
        Expected columns:
          grn_number, po_number or invoice_number, received_date,
          received_by, supplier_id or supplier_name
        """
        df = self._read(path)
        df = self._standardise(df, {
            "receipt_no":       "grn_number",
            "delivery_no":      "grn_number",
            "acceptance_no":    "grn_number",
            "date_received":    "received_date",
            "delivery_date":    "received_date",
            "acceptance_date":  "received_date",
            "confirmed_by":     "received_by",
            "signed_off_by":    "received_by",
        })
        df["received_date"] = pd.to_datetime(df.get("received_date"), errors="coerce")
        self._grn_df = df
        log.info("SubstanceChecker: loaded %d GRN records", len(df))
        return self

    def load_approved_vendors(self, path: str) -> "SubstanceChecker":
        """
        Expected columns:
          supplier_id or supplier_name, status (Active/Inactive),
          approved_date, expiry_date (optional)
        """
        df = self._read(path)
        df = self._standardise(df, {
            "vendor":      "supplier_name",
            "vendor_name": "supplier_name",
            "vendor_id":   "supplier_id",
        })
        if "status" in df.columns:
            self._vendor_df = df
        else:
            df["status"] = "Active"
            self._vendor_df = df
        log.info("SubstanceChecker: loaded %d vendor records", len(df))
        return self

    def load_budget_tracker(self, path: str) -> "SubstanceChecker":
        """
        Expected columns:
          task_code, total_budget, spent_to_date, remaining_budget
        """
        df = self._read(path)
        df = self._standardise(df, {
            "project_code":    "task_code",
            "project":         "task_code",
            "budget":          "total_budget",
            "total":           "total_budget",
            "spent":           "spent_to_date",
            "actuals":         "spent_to_date",
            "remaining":       "remaining_budget",
            "balance":         "remaining_budget",
        })
        # Compute remaining if not provided
        if "remaining_budget" not in df.columns and \
           "total_budget" in df.columns and "spent_to_date" in df.columns:
            df["remaining_budget"] = (
                pd.to_numeric(df["total_budget"], errors="coerce") -
                pd.to_numeric(df["spent_to_date"], errors="coerce")
            )
        self._budget_df = df
        log.info("SubstanceChecker: loaded %d budget records", len(df))
        return self

    # ── Main check ────────────────────────────────────────────────────────────

    def check(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run all available substance checks against the GL DataFrame.
        Returns df with added columns:
          substance_score      : 0–6 (higher = better documented)
          substance_risk       : 'high' | 'medium' | 'low'
          substance_flags      : pipe-separated list of failed checks
          po_match_found       : bool
          po_amount_deviation  : % deviation from matched PO amount
          po_date_before_inv   : bool — PO raised before invoice (correct order)
          grn_match_found      : bool
          vendor_approved      : bool
          task_budget_ok       : bool
        """
        out = df.copy()

        # Initialise all columns — use object dtype so True/False/None coexist
        out["po_match_found"]      = False
        out["po_amount_deviation"] = np.nan
        out["po_date_before_inv"]  = None      # object → accepts True/False/None
        out["grn_match_found"]     = False
        out["vendor_approved"]     = None
        out["task_budget_ok"]      = None

        n_checks_available = 0

        if self._po_df is not None:
            n_checks_available += 3
            out = self._check_po_match(out)

        if self._grn_df is not None:
            n_checks_available += 1
            out = self._check_grn_match(out)

        if self._vendor_df is not None:
            n_checks_available += 1
            out = self._check_vendor_approval(out)

        if self._budget_df is not None:
            n_checks_available += 1
            out = self._check_budget(out)

        if n_checks_available == 0:
            log.warning(
                "SubstanceChecker: no supplementary data loaded. "
                "Load at least a PO register to enable substance checks."
            )
            out["substance_score"] = np.nan
            out["substance_risk"]  = "unchecked"
            out["substance_flags"] = ""
            return out

        # Compute substance score and risk
        out = self._compute_score(out, n_checks_available)

        log.info(
            "SubstanceChecker: %d checks run. "
            "High risk: %d  Medium: %d  Low: %d",
            n_checks_available,
            (out["substance_risk"] == "high").sum(),
            (out["substance_risk"] == "medium").sum(),
            (out["substance_risk"] == "low").sum(),
        )
        return out

    # ── Individual checks ─────────────────────────────────────────────────────

    def _check_po_match(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        For each GL line, look for a PO from the same supplier
        with a matching amount (within tolerance).

        Matching strategy:
          1. supplier_id exact match (preferred)
          2. normalized_supplier_name match (fallback)
          3. Amount within AMOUNT_TOLERANCE_PCT
        """
        po = self._po_df.copy()

        for idx, row in df.iterrows():
            # Find POs for this supplier
            if "supplier_id" in po.columns and row.get("supplier_id"):
                matches = po[po["supplier_id"] == row["supplier_id"]]
            elif "supplier_name" in po.columns:
                matches = po[
                    po["supplier_name"].str.upper() ==
                    str(row.get("normalized_supplier_name", "")).upper()
                ]
            else:
                continue

            if matches.empty:
                continue

            # Check amount match
            inv_amount = abs(row.get("amount_abs", 0))
            if inv_amount == 0:
                continue

            amt_col = "po_amount" if "po_amount" in matches.columns else None
            if amt_col:
                amount_devs = (
                    (matches[amt_col] - inv_amount).abs() / inv_amount
                )
                best_match = matches[amount_devs <= self.amount_tolerance]

                if not best_match.empty:
                    df.loc[idx, "po_match_found"] = True
                    df.loc[idx, "po_amount_deviation"] = float(
                        amount_devs[best_match.index].min()
                    )

                    # Check date ordering: PO date should precede invoice date
                    inv_date = row.get("invoice_date") or row.get("posting_date")
                    if pd.notna(inv_date) and "po_date" in best_match.columns:
                        po_date = best_match.iloc[0]["po_date"]
                        if pd.notna(po_date):
                            days_diff = (
                                pd.to_datetime(inv_date) -
                                pd.to_datetime(po_date)
                            ).days
                            # PO before invoice (with small slack for retroactive POs)
                            df.loc[idx, "po_date_before_inv"] = (
                                days_diff >= -self.date_slack_days
                            )
                else:
                    # PO found for supplier but amount doesn't match
                    df.loc[idx, "po_match_found"] = False
                    df.loc[idx, "po_amount_deviation"] = float(
                        amount_devs.min()
                    )

        return df

    def _check_grn_match(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Look for a GRN linked to the same supplier and invoice/PO number.
        """
        grn = self._grn_df.copy()

        for idx, row in df.iterrows():
            inv_no = str(row.get("invoice_number", "")).strip()

            # Match on invoice number (primary) or supplier name
            by_inv = pd.DataFrame()
            if inv_no and "invoice_number" in grn.columns:
                by_inv = grn[grn["invoice_number"].astype(str).str.strip() == inv_no]

            if not by_inv.empty:
                df.loc[idx, "grn_match_found"] = True
                continue

            # Fallback: match on PO number
            if "po_number" in grn.columns and "po_number" in row:
                po_no = str(row.get("po_number", "")).strip()
                by_po = grn[grn["po_number"].astype(str).str.strip() == po_no]
                if not by_po.empty:
                    df.loc[idx, "grn_match_found"] = True

        return df

    def _check_vendor_approval(self, df: pd.DataFrame) -> pd.DataFrame:
        """Check whether each supplier is on the approved vendor list."""
        vendor = self._vendor_df.copy()

        # Build lookup: supplier_id → approved bool
        if "supplier_id" in vendor.columns:
            key_col = "supplier_id"
        else:
            key_col = "supplier_name"
            vendor[key_col] = vendor[key_col].str.upper()

        active = vendor[
            vendor.get("status", pd.Series("Active", index=vendor.index))
            .str.upper().isin(["ACTIVE", "APPROVED", "YES", "Y", "1"])
        ][key_col].unique()

        if key_col == "supplier_id":
            df["vendor_approved"] = df["supplier_id"].isin(active)
        else:
            df["vendor_approved"] = (
                df["normalized_supplier_name"].str.upper().isin(
                    [v.upper() for v in active]
                )
            )

        return df

    def _check_budget(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Check if the task/project code has sufficient remaining budget.
        Flags when remaining budget < 10% of total, or is negative.
        """
        budget = self._budget_df.copy()
        if "task_code" not in budget.columns or "task_code" not in df.columns:
            return df

        budget["task_code"] = budget["task_code"].astype(str).str.strip()
        budget["_budget_ok"] = True

        if "remaining_budget" in budget.columns:
            budget["remaining_budget"] = pd.to_numeric(
                budget["remaining_budget"], errors="coerce"
            )
            if "total_budget" in budget.columns:
                budget["total_budget"] = pd.to_numeric(
                    budget["total_budget"], errors="coerce"
                )
                threshold = budget["total_budget"] * BUDGET_BUFFER_PCT
                budget["_budget_ok"] = budget["remaining_budget"] > threshold
            else:
                budget["_budget_ok"] = budget["remaining_budget"] > 0

        lookup = budget.set_index("task_code")["_budget_ok"].to_dict()

        df["task_budget_ok"] = df["task_code"].astype(str).map(lookup)
        # NaN for task codes not in budget tracker (unknown → not checked)
        return df

    # ── Score computation ─────────────────────────────────────────────────────

    def _compute_score(self, df: pd.DataFrame, max_score: int) -> pd.DataFrame:
        """Compute substance score and risk band."""

        score = pd.Series(0, index=df.index, dtype=float)
        flags = pd.Series("", index=df.index)

        # PO checks (max 3 points)
        if self._po_df is not None:
            po_found = df["po_match_found"].fillna(False)
            score += po_found.astype(int)
            flags[~po_found] += "NO_PO_MATCH|"

            po_date_ok = df["po_date_before_inv"].fillna(True)
            score += po_date_ok.astype(float).fillna(0)
            flags[po_date_ok == False] += "PO_AFTER_INVOICE|"

            # Amount deviation: 0 deviation = 1 point, scales down to 0
            dev = df["po_amount_deviation"].fillna(1.0)
            amount_ok = dev <= self.amount_tolerance
            score += amount_ok.astype(int)
            flags[po_found & ~amount_ok] += "PO_AMOUNT_MISMATCH|"

        # GRN check (1 point)
        if self._grn_df is not None:
            grn_found = df["grn_match_found"].fillna(False)
            score += grn_found.astype(int)
            flags[~grn_found] += "NO_GRN_FOUND|"

        # Vendor approval (1 point)
        if self._vendor_df is not None:
            vendor_ok = df["vendor_approved"].fillna(False)
            score += vendor_ok.astype(int)
            flags[~vendor_ok] += "VENDOR_NOT_APPROVED|"

        # Budget (1 point)
        if self._budget_df is not None:
            budget_ok = df["task_budget_ok"].fillna(True)
            score += budget_ok.astype(float).fillna(0)
            flags[budget_ok == False] += "TASK_OVER_BUDGET|"

        df["substance_score"] = score
        df["substance_flags"] = flags.str.rstrip("|")

        # Risk band based on proportion of checks passed
        pct = score / max(max_score, 1)
        df["substance_risk"] = "low"
        df.loc[pct < 0.67, "substance_risk"] = "medium"
        df.loc[pct < 0.34, "substance_risk"] = "high"

        return df

    # ── Helpers ───────────────────────────────────────────────────────────────

    def summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a summary of substance check results."""
        if "substance_risk" not in df.columns:
            return pd.DataFrame()

        rows = []
        for flag in ["NO_PO_MATCH", "PO_AFTER_INVOICE", "PO_AMOUNT_MISMATCH",
                     "NO_GRN_FOUND", "VENDOR_NOT_APPROVED", "TASK_OVER_BUDGET"]:
            count = df["substance_flags"].str.contains(flag, na=False).sum()
            if count > 0:
                rows.append({"flag": flag, "count": count,
                             "pct_of_total": f"{100*count/len(df):.1f}%"})

        return pd.DataFrame(rows)

    @staticmethod
    def _read(path: str) -> pd.DataFrame:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Substance data not found: {path}")
        if p.suffix in (".xlsx", ".xlsm"):
            return pd.read_excel(p)
        try:
            return pd.read_csv(p, encoding="utf-8")
        except UnicodeDecodeError:
            return pd.read_csv(p, encoding="latin-1")

    @staticmethod
    def _standardise(df: pd.DataFrame, aliases: dict) -> pd.DataFrame:
        """Apply column aliases (case-insensitive)."""
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        rename = {
            col: aliases[col]
            for col in df.columns
            if col in aliases and aliases[col] not in df.columns
        }
        return df.rename(columns=rename)
