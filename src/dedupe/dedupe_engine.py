"""
dedupe_engine.py
----------------
Duplicate detection gate — runs before the ML model.

Seven strategies
----------------
  1. Exact match         : supplier + account + CC + date + amount
  2. Near match          : same supplier + account, amount ±1%, date ±10d
  3. Fuzzy invoice       : same supplier + amount, invoice numbers differ by ≤2 chars
  4. Supplier alias      : different supplier_id but same normalized_supplier_name
  5. Unreversed accrual  : ACCRUAL entry with no matching REVERSAL within 45 days
  6. Invoice reuse ★     : same supplier + same invoice number appearing > once
  7. Missing invoice     : AP entry with no invoice number at all

Strategies 6 and 7 are the most direct documentary controls.
A supplier's invoice number should be unique per supplier — appearing
twice means either a duplicate payment or a deliberate workaround.
Missing invoice on an AP entry is a control failure in itself.

Invoice reuse exception logic
------------------------------
Two entries sharing the same invoice number are allowed (downgraded
from BLOCK to REVIEW) only when:
  - One entry is a credit note (amount < 0) and the pair nets to ~zero
  - Description contains instalment/partial/progress keywords
  - A reason_code column is present and non-empty

All other cases: flag as HIGH risk duplicate.
"""

import numpy as np
import pandas as pd

try:
    from rapidfuzz.distance import Levenshtein
    _HAS_RAPIDFUZZ = True
except ImportError:
    _HAS_RAPIDFUZZ = False

NEAR_DATE_DAYS   = 10
NEAR_AMOUNT_PCT  = 0.01    # 1%
ACCRUAL_WINDOW   = 45      # days to look for a reversal
NET_ZERO_TOL     = 0.02    # 2% — credit note net-zero tolerance

# Keywords that legitimise multiple entries on the same invoice number
_INSTALMENT_KEYWORDS = [
    "PARTIAL", "INSTALMENT", "INSTALLMENT", "PROGRESS",
    "MILESTONE", "ADVANCE", "DEPOSIT", "RETENTION",
    "STAGE", "DRAW", "CLAIM",
]


def _ensure_tracking_columns(out: pd.DataFrame) -> pd.DataFrame:
    """Ensure traceability columns exist for pair/group review."""
    if "entry_id" not in out.columns:
        out["entry_id"] = out.index + 1
    if "duplicate_group_id" not in out.columns:
        out["duplicate_group_id"] = ""
    if "duplicate_match_entry_ids" not in out.columns:
        out["duplicate_match_entry_ids"] = ""
    if "duplicate_strategy" not in out.columns:
        out["duplicate_strategy"] = ""
    return out


def _append_match(out: pd.DataFrame, idxs, strategy: str, group_id: str) -> None:
    """Mark matched rows and keep the counterpart entry_ids for auditors."""
    idxs = list(idxs)
    entry_ids = out.loc[idxs, "entry_id"].astype(str).tolist()
    for idx in idxs:
        others = [eid for eid in entry_ids if eid != str(out.at[idx, "entry_id"])]
        existing = str(out.at[idx, "duplicate_match_entry_ids"] or "")
        existing_set = {x for x in existing.split("|") if x}
        merged = sorted(existing_set.union(others), key=lambda x: (len(x), x))
        out.at[idx, "duplicate_match_entry_ids"] = "|".join(merged)
        if not out.at[idx, "duplicate_group_id"]:
            out.at[idx, "duplicate_group_id"] = group_id
        existing_strategy = str(out.at[idx, "duplicate_strategy"] or "")
        if strategy not in existing_strategy.split("|"):
            out.at[idx, "duplicate_strategy"] = (existing_strategy + "|" + strategy).strip("|")


# ── 1. Exact duplicate ────────────────────────────────────────────────────────

def detect_exact_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Exact duplicate using signed amount where available.

    Important: using amount_abs alone can falsely match a valid accrual
    and its reversal (+10,000 / -10,000). We therefore prefer the signed
    amount column and fall back to amount_abs only for legacy test frames.
    """
    out = _ensure_tracking_columns(df.copy())
    amount_key = "amount" if "amount" in out.columns else "amount_abs"
    keys = ["normalized_supplier_name", "account_code", "cost_centre",
            "posting_date", amount_key]
    out["dup_exact"] = out.duplicated(subset=keys, keep=False)

    for group_no, (_, grp) in enumerate(out[out["dup_exact"]].groupby(keys), start=1):
        _append_match(out, grp.index, "exact", f"EXACT-{group_no:05d}")
    return out


# ── 2. Near duplicate (vectorized) ───────────────────────────────────────────

def detect_near_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Same supplier + account, amount within ±1%, posting within ±10 days.

    Both sides of the pair are marked. The previous version only marked
    the later line, which made reviewer investigation harder.
    """
    out = _ensure_tracking_columns(df.copy())
    out["dup_near"] = False

    work = out[out["posting_date"].notna()].copy()
    if work.empty:
        return out
    work = work.sort_values(
        ["normalized_supplier_name", "account_code", "posting_date", "amount_abs"]
    )

    shifted_date   = work["posting_date"].shift(1)
    shifted_amount = work["amount_abs"].shift(1)
    shifted_sup    = work["normalized_supplier_name"].shift(1)
    shifted_acct   = work["account_code"].shift(1)
    shifted_idx    = work.index.to_series().shift(1)

    date_diff   = (work["posting_date"] - shifted_date).dt.days.abs()
    amount_diff = (
        (work["amount_abs"] - shifted_amount).abs()
        / shifted_amount.replace(0, np.nan)
    ).fillna(1)
    same_group  = (
        work["normalized_supplier_name"].eq(shifted_sup) &
        work["account_code"].eq(shifted_acct)
    )

    near_mask = same_group & (date_diff <= NEAR_DATE_DAYS) & (amount_diff <= NEAR_AMOUNT_PCT)
    for group_no, (idx, prev_idx) in enumerate(zip(work[near_mask].index, shifted_idx[near_mask]), start=1):
        if pd.isna(prev_idx):
            continue
        pair = [int(prev_idx), idx]
        out.loc[pair, "dup_near"] = True
        _append_match(out, pair, "near", f"NEAR-{group_no:05d}")
    return out


# ── 3. Fuzzy invoice number ───────────────────────────────────────────────────

def _normalize_inv(inv: str) -> str:
    """Normalize invoice numbers for exact/fuzzy matching."""
    import re
    s = str(inv or "").upper().strip()
    s = re.sub(r"[^A-Z0-9]", "", s)
    # Remove leading zeros only where the whole invoice is numeric.
    if s.isdigit():
        s = s.lstrip("0") or "0"
    return s


def detect_fuzzy_invoice_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Same supplier + same amount, invoice numbers differ by ≤ 2 characters
    after stripping separators.
    Requires rapidfuzz; skips gracefully if not installed.
    """
    out = _ensure_tracking_columns(df.copy())
    out["dup_fuzzy_invoice"] = False

    if not _HAS_RAPIDFUZZ:
        return out

    work = out[
        out["invoice_number"].ne("") & out["amount_abs"].gt(0)
    ].copy()
    work["_inv_norm"] = work["invoice_number"].apply(_normalize_inv)

    pair_no = 0
    for sup, grp in work.groupby("normalized_supplier_name"):
        if len(grp) < 2:
            continue
        rows = list(grp.sort_values("amount_abs").iterrows())
        for i, (idx_a, row_a) in enumerate(rows):
            for idx_b, row_b in rows[i+1:]:
                if row_b["amount_abs"] - row_a["amount_abs"] > row_a["amount_abs"] * 0.01:
                    break
                dist = Levenshtein.distance(row_a["_inv_norm"], row_b["_inv_norm"])
                if 0 < dist <= 2:
                    pair_no += 1
                    out.loc[idx_a, "dup_fuzzy_invoice"] = True
                    out.loc[idx_b, "dup_fuzzy_invoice"] = True
                    _append_match(out, [idx_a, idx_b], "fuzzy_invoice", f"FUZZYINV-{pair_no:05d}")

    return out


# ── 4. Supplier alias ─────────────────────────────────────────────────────────

def detect_supplier_alias_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Different supplier_id values sharing the same normalized supplier name
    and the same normalised invoice + amount. Preserves original index.
    """
    out = _ensure_tracking_columns(df.copy())
    out["dup_supplier_alias"] = False

    if "invoice_number" not in out.columns:
        return out

    work = out[
        out["invoice_number"].fillna("").ne("") & out["amount_abs"].gt(0)
    ].copy()
    if work.empty:
        return out

    work["_orig_index"] = work.index
    work["_invoice_norm"] = work["invoice_number"].apply(_normalize_inv)

    keys = ["normalized_supplier_name", "_invoice_norm", "amount_abs"]
    grp = (
        work.groupby(keys)["supplier_id"]
        .nunique()
        .reset_index(name="_n_ids")
    )
    aliased = grp[grp["_n_ids"] > 1][keys]
    if aliased.empty:
        return out

    merged = work.merge(aliased, on=keys, how="inner")
    out.loc[merged["_orig_index"].values, "dup_supplier_alias"] = True
    for group_no, (_, grp2) in enumerate(merged.groupby(keys), start=1):
        idxs = grp2["_orig_index"].tolist()
        _append_match(out, idxs, "supplier_alias", f"ALIAS-{group_no:05d}")
    return out


# ── 5. Unreversed accrual ─────────────────────────────────────────────────────

def detect_unreversed_accruals(df: pd.DataFrame) -> pd.DataFrame:
    """
    ACCRUAL entry where no matching REVERSAL exists within ACCRUAL_WINDOW days.
    Matching criteria: same supplier, account, cost_centre, amount within ±2%.
    """
    out = df.copy()
    out["dup_unreversed_accrual"] = False

    accruals  = out[out["je_type"] == "ACCRUAL"].copy()
    reversals = out[out["je_type"] == "REVERSAL"].copy()

    if accruals.empty or reversals.empty:
        return out

    for idx, acc in accruals.iterrows():
        match = reversals[
            (reversals["normalized_supplier_name"] == acc["normalized_supplier_name"]) &
            (reversals["account_code"] == acc["account_code"]) &
            (reversals["cost_centre"]  == acc["cost_centre"]) &
            (
                (reversals["amount_abs"] - acc["amount_abs"]).abs()
                / max(acc["amount_abs"], 1) <= 0.02
            )
        ]
        if match.empty:
            out.loc[idx, "dup_unreversed_accrual"] = True
            continue
        # Check if any reversal is within the window
        date_diffs = (match["posting_date"] - acc["posting_date"]).dt.days
        if not (date_diffs.between(0, ACCRUAL_WINDOW)).any():
            out.loc[idx, "dup_unreversed_accrual"] = True

    return out


# ── 6. Invoice number reuse ───────────────────────────────────────────────────

def detect_invoice_number_reuse(df: pd.DataFrame) -> pd.DataFrame:
    """
    Invoice uniqueness constraint.

    A supplier's invoice number is assigned by the supplier and should
    appear only ONCE in the AP ledger. Two entries with the same
    supplier + invoice_number = almost always a duplicate payment.

    Risk levels
    -----------
    HIGH  : same supplier + invoice, amounts are both positive
            (two payments for the same invoice — likely duplicate)

    MEDIUM: same supplier + invoice, one is negative
            (credit note pair — check they net to zero)

    MEDIUM: same supplier + invoice, description contains instalment
            keywords — may be legitimate progress billing

    LOW   : same supplier + invoice, a reason_code column is present
            and non-empty — someone documented why

    Note
    ----
    We key on normalized_supplier_name (not supplier_id) because
    the same legal entity often has multiple vendor IDs. Using the
    normalised name catches the alias scenario too.
    Blank invoice numbers are skipped here — handled by strategy 7.
    """
    out = _ensure_tracking_columns(df.copy())
    out["dup_invoice_reuse"]      = False
    out["dup_invoice_reuse_risk"] = ""   # 'high' | 'medium' | 'low' | ''

    # Only look at rows with a non-blank invoice number
    has_inv = out["invoice_number"].fillna("").ne("")
    work    = out[has_inv].copy()
    work["_invoice_norm"] = work["invoice_number"].apply(_normalize_inv)

    if work.empty:
        return out

    # Group by supplier + normalized invoice number
    key = ["normalized_supplier_name", "_invoice_norm"]
    groups = work.groupby(key)

    for (supplier, inv_no), grp in groups:
        if len(grp) < 2:
            continue   # unique — no issue

        # ── Classify risk ─────────────────────────────────────────────────────

        amounts  = grp["amount"]
        pos_rows = grp[amounts > 0]
        neg_rows = grp[amounts < 0]

        # Check for instalment keywords in any description
        desc_combined = " ".join(
            grp["description"].fillna("").str.upper()
        )
        is_instalment = any(
            kw in desc_combined for kw in _INSTALMENT_KEYWORDS
        )

        # Check for a populated reason_code field
        has_reason = (
            "reason_code" in grp.columns and
            grp["reason_code"].fillna("").ne("").any()
        )

        # Credit note pair: one positive, one negative, net ≈ zero
        is_credit_note_pair = (
            not pos_rows.empty and not neg_rows.empty and
            abs(pos_rows["amount"].sum() + neg_rows["amount"].sum()) /
            max(pos_rows["amount"].abs().sum(), 1) <= NET_ZERO_TOL
        )

        if has_reason:
            risk = "low"
        elif is_instalment:
            risk = "medium"
        elif is_credit_note_pair:
            risk = "medium"
        else:
            risk = "high"

        # Flag all rows in this group
        out.loc[grp.index, "dup_invoice_reuse"]      = True
        out.loc[grp.index, "dup_invoice_reuse_risk"] = risk
        _append_match(out, grp.index, "invoice_reuse", f"INVREUSE-{supplier}-{inv_no}")

    return out


# ── 7. Missing invoice number on AP entries ───────────────────────────────────

def detect_missing_invoice(df: pd.DataFrame) -> pd.DataFrame:
    """
    AP entries must reference an invoice.

    je_type = 'AP' with a blank invoice_number is a control failure.
    It means the payment has no supporting document reference, making
    it impossible to three-way match or independently verify.

    Common legitimate exceptions (downgraded to 'info' not 'high'):
      - MANUAL journal entries (already flagged by rule_engine)
      - ACCRUAL entries (expected to have no invoice yet)
      - REVERSAL entries (referencing a prior entry, not a new invoice)

    We flag AP-type entries only. Other je_types are excluded.
    """
    out = df.copy()
    out["dup_missing_invoice"] = False

    is_ap      = out["je_type"].str.upper().isin(["AP", "INVOICE", "VENDOR"])
    is_blank   = out["invoice_number"].fillna("").str.strip().eq("")

    out.loc[is_ap & is_blank, "dup_missing_invoice"] = True

    return out


# ── Master function ───────────────────────────────────────────────────────────

def apply_dedupe_checks(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all seven duplicate detection strategies in order.

    Strategy priority for duplicate_reason (first match wins):
      invoice_reuse HIGH > exact > near > fuzzy > alias > accrual
      > invoice_reuse MEDIUM/LOW > missing_invoice
    """
    df = detect_exact_duplicates(df)
    df = detect_near_duplicates(df)
    df = detect_fuzzy_invoice_duplicates(df)
    df = detect_supplier_alias_duplicates(df)
    df = detect_unreversed_accruals(df)
    df = detect_invoice_number_reuse(df)
    df = detect_missing_invoice(df)

    dup_cols = [c for c in df.columns if c.startswith("dup_")
                and c not in ("dup_invoice_reuse_risk",)]
    df["duplicate_flag"] = df[dup_cols].any(axis=1)

    # ── Duplicate reason (descriptive, for report) ─────────────────────────────
    df["duplicate_reason"]    = ""
    df["duplicate_risk_level"] = ""   # 'high' | 'medium' | 'low' | ''

    # Invoice reuse HIGH — most important, surfaces first
    inv_high = df.get("dup_invoice_reuse", False) & \
               df.get("dup_invoice_reuse_risk", "").eq("high")
    df.loc[inv_high, "duplicate_reason"] = (
        "INVOICE REUSE (HIGH): Same invoice number appears more than once "
        "for this supplier with no credit note or instalment explanation. "
        "Likely duplicate payment — block pending investigation."
    )
    df.loc[inv_high, "duplicate_risk_level"] = "high"

    reason_map = [
        ("dup_exact",
         "Exact duplicate: identical supplier, account, cost centre, date and amount.",
         "high"),
        ("dup_near",
         "Near duplicate: same supplier/account, similar amount and posting date.",
         "high"),
        ("dup_fuzzy_invoice",
         "Fuzzy invoice number match: likely same invoice keyed with different separators.",
         "high"),
        ("dup_supplier_alias",
         "Supplier alias: same invoice paid under two different vendor IDs.",
         "high"),
        ("dup_unreversed_accrual",
         "Unreversed accrual: accrual entry with no matching reversal found.",
         "medium"),
    ]
    for col, reason, risk in reason_map:
        if col in df.columns:
            mask = df[col] & df["duplicate_reason"].eq("")
            df.loc[mask, "duplicate_reason"]    = reason
            df.loc[mask, "duplicate_risk_level"] = risk

    # Invoice reuse MEDIUM (credit note / instalment)
    inv_med = df.get("dup_invoice_reuse", False) & \
              df.get("dup_invoice_reuse_risk", "").eq("medium")
    mask = inv_med & df["duplicate_reason"].eq("")
    df.loc[mask, "duplicate_reason"] = (
        "Invoice reuse (MEDIUM): Same invoice number used more than once — "
        "credit note pair or instalment keyword detected. Verify net amount."
    )
    df.loc[mask, "duplicate_risk_level"] = "medium"

    # Invoice reuse LOW (reason documented)
    inv_low = df.get("dup_invoice_reuse", False) & \
              df.get("dup_invoice_reuse_risk", "").eq("low")
    mask = inv_low & df["duplicate_reason"].eq("")
    df.loc[mask, "duplicate_reason"] = (
        "Invoice reuse (LOW): Same invoice number used more than once — "
        "reason code present. Review to confirm legitimacy."
    )
    df.loc[mask, "duplicate_risk_level"] = "low"

    # Missing invoice (AP entry)
    if "dup_missing_invoice" in df.columns:
        mask = df["dup_missing_invoice"] & df["duplicate_reason"].eq("")
        df.loc[mask, "duplicate_reason"] = (
            "Missing invoice reference: AP entry has no invoice number. "
            "Cannot perform three-way match — requires supporting document."
        )
        df.loc[mask, "duplicate_risk_level"] = "medium"

    return df
