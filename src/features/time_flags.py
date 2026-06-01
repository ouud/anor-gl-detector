"""
time_flags.py
-------------
Time-based and segregation-of-duties features.

Fix vs original version
------------------------
Month-end detection:
  OLD: day_of_month.isin([28, 29, 30, 31])
       → Day 28 in February IS month-end, but day 28 in March is NOT.
       → Every 28th of any month got flagged as month-end. Wrong.

  NEW: (days_in_month - day_of_month) < 3
       → Last 3 calendar days of any month, regardless of month length.
       → Correct for Feb (28/29), Apr (30), Dec (31), etc.
"""

import pandas as pd

BUSINESS_HOUR_START = 6
BUSINESS_HOUR_END   = 22
PERIOD_END_WINDOW   = 3   # last N days of month


def add_time_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["posting_date"] = pd.to_datetime(out["posting_date"])

    # Hour from "HH:MM" string
    out["hour_of_day"] = (
        out["posting_time"].str.split(":").str[0].astype(float)
    )
    out["day_of_week"]  = out["posting_date"].dt.dayofweek   # 0=Mon
    out["day_of_month"] = out["posting_date"].dt.day

    out["is_after_hours"] = (
        (out["hour_of_day"] < BUSINESS_HOUR_START) |
        (out["hour_of_day"] >= BUSINESS_HOUR_END)
    ).astype(int)

    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    # Correct month-end detection
    days_in_month = out["posting_date"].dt.days_in_month
    out["is_period_end"] = (
        (days_in_month - out["day_of_month"]) < PERIOD_END_WINDOW
    ).astype(int)

    # Invoice lag
    if "invoice_date" in out.columns:
        out["invoice_date"] = pd.to_datetime(out["invoice_date"])
        out["days_since_invoice"] = (
            (out["posting_date"] - out["invoice_date"]).dt.days
            .clip(lower=0).fillna(0).astype(float)
        )
    else:
        out["days_since_invoice"] = 0.0

    # Segregation of duties
    out["is_same_user_approve"] = (
        out["prepared_by"].str.strip().eq(out["approved_by"].str.strip()) &
        out["prepared_by"].ne("")
    ).astype(int)

    out["is_manual_je"]  = (out["je_type"] == "MANUAL").astype(int)
    out["is_reversal"]   = (out["je_type"] == "REVERSAL").astype(int)
    out["is_accrual"]    = (out["je_type"] == "ACCRUAL").astype(int)
    out["is_no_description"] = (
        out["description"].isna() | out["description"].str.strip().eq("")
    ).astype(int)

    return out
