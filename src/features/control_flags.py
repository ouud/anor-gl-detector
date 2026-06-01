"""
control_flags.py
----------------
Amount-based control-evasion pattern features.
"""

import numpy as np
import pandas as pd

ROUND_DOLLAR_THRESHOLD = 10_000
DEFAULT_APPROVAL_LIMITS = [2_500, 5_000, 10_000, 25_000, 50_000, 100_000]
PROXIMITY_WINDOW = 0.02
EPS = 1e-9


def _round_dollar_score(amount: float) -> float:
    if amount <= 0:
        return 0.0
    s = f"{abs(amount):.0f}"
    trailing  = len(s) - len(s.rstrip("0"))
    magnitude = len(s)
    return trailing / max(magnitude, 1)


def _threshold_proximity(amount: float, limits: list[float]) -> float:
    best = 0.0
    abs_amt = abs(amount)
    for limit in limits:
        lower = limit * (1 - PROXIMITY_WINDOW)
        if lower <= abs_amt < limit:
            best = max(best, 1.0 - (limit - abs_amt) / limit)
    return best


def add_control_flags(
    df: pd.DataFrame,
    approval_limits: list[float] = None,
    round_threshold: float = ROUND_DOLLAR_THRESHOLD,
) -> pd.DataFrame:
    if approval_limits is None:
        approval_limits = DEFAULT_APPROVAL_LIMITS

    out = df.copy()
    amounts = out["amount"]

    out["log_amount"]         = np.log1p(amounts.abs())
    out["is_negative"]        = (amounts < 0).astype(int)
    out["round_dollar_score"] = amounts.apply(_round_dollar_score)
    out["is_round_dollar"]    = (
        (amounts.abs() >= round_threshold) & (amounts.abs() % 1000 == 0)
    ).astype(int)
    out["threshold_proximity"] = amounts.apply(
        lambda a: _threshold_proximity(a, approval_limits)
    )
    out["is_near_threshold"] = (out["threshold_proximity"] > 0).astype(int)
    return out
