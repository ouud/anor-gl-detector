"""
rule_engine.py
--------------
Deterministic policy rules — hard violations regardless of statistics.

Merged from your version + additional rules from the Anor spec.
Your manual_keyword rule is kept — it's a good practical signal.

Rules added vs your version
----------------------------
- rule_short_description (kept yours)
- rule_missing_task      (new — closed/empty task code)
- rule_round_dollar      (from control_flags, surfaced here as a rule)
- rule_near_threshold    (sub-threshold splitting signal)
"""

import pandas as pd


MANUAL_KEYWORDS = [
    "MANUAL", "ADJUSTMENT", "ADJ", "RECLASS", "CORRECTION",
    "ACCRUAL", "REVERSAL", "WRITE OFF", "MISC", "URGENT",
    "AS DISCUSSED", "ONE TIME", "ONE-TIME", "PLUG",
]

LARGE_AMOUNT_DEFAULT = 100_000

DATA_QUALITY_RULES = {
    "rule_incomplete_account_mapping",
    "rule_unknown_posting_direction",
    "rule_missing_cost_centre",
    "rule_missing_task",
}


def apply_rules(
    df: pd.DataFrame,
    large_amount_threshold: float = LARGE_AMOUNT_DEFAULT,
) -> pd.DataFrame:
    out = df.copy()

    # ── Completeness ──────────────────────────────────────────────────────────
    out["rule_missing_account"]     = out["account_code"].eq("")
    out["rule_missing_cost_centre"] = out["cost_centre"].eq("")
    out["rule_zero_amount"]         = out["amount_abs"].eq(0)

    # ── Amount ────────────────────────────────────────────────────────────────
    out["rule_large_amount"] = out["amount_abs"] >= large_amount_threshold

    # Round-dollar (use pre-computed flag if present, else compute)
    if "is_round_dollar" in out.columns:
        out["rule_round_dollar"] = out["is_round_dollar"].astype(bool)
    else:
        out["rule_round_dollar"] = (
            (out["amount_abs"] >= 10_000) & (out["amount_abs"] % 1000 == 0)
        )

    # Sub-threshold splitting
    if "is_near_threshold" in out.columns:
        out["rule_near_threshold"] = out["is_near_threshold"].astype(bool)
    else:
        out["rule_near_threshold"] = False

    # ── Timing ────────────────────────────────────────────────────────────────
    out["rule_weekend_posting"] = out["posting_date"].dt.dayofweek.isin([5, 6])

    if "is_after_hours" in out.columns:
        out["rule_after_hours"] = out["is_after_hours"].astype(bool)
    else:
        out["rule_after_hours"] = False

    # ── Segregation of duties ─────────────────────────────────────────────────
    out["rule_same_preparer_approver"] = (
        out["prepared_by"].ne("") &
        out["approved_by"].ne("") &
        out["prepared_by"].eq(out["approved_by"])
    )

    # ── Description ───────────────────────────────────────────────────────────
    out["rule_short_description"] = out["description"].str.len() <= 5

    pattern = "|".join(MANUAL_KEYWORDS)
    out["rule_manual_keyword"] = out["description"].str.contains(
        pattern, case=False, na=False
    )

    # ── Task code ─────────────────────────────────────────────────────────────
    out["rule_missing_task"] = out["task_code"].eq("")

    # ── Aggregate breach count ────────────────────────────────────────────────
    rule_cols = [
        c for c in out.columns
        if c.startswith("rule_") and c not in {"rule_breach_count"}
    ]
    out["rule_breach_count"] = out[rule_cols].astype(int).sum(axis=1)
    risk_rule_cols = [c for c in rule_cols if c not in DATA_QUALITY_RULES]
    out["risk_rule_breach_count"] = (
        out[risk_rule_cols].astype(int).sum(axis=1)
        if risk_rule_cols
        else 0
    )

    return out
