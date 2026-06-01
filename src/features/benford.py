"""
benford.py
----------
Benford's Law analysis at the GL account level.

What Benford's Law says
-----------------------
In naturally occurring financial data spanning multiple orders of magnitude,
the leading digit is NOT uniformly distributed:

  Digit 1 appears ~30.1% of the time
  Digit 2 appears ~17.6%
  ...
  Digit 9 appears  ~4.6%

This happens because financial amounts grow multiplicatively (revenue
doubles, costs scale with volume). Multiplicative processes produce
log-uniform distributions, which have this leading-digit property.

When to apply Benford
---------------------
✓ GL account populations spanning multiple orders of magnitude
✓ Large populations — need > 300 transactions for a reliable chi-square
✓ Amounts generated naturally (not fixed-price contracts)

✗ Fixed-price suppliers — amounts are set by humans, not nature
✗ Small populations (< 300) — test becomes unreliable
✗ Narrow amount ranges (e.g. all between $900–$1,100)

We apply Benford at the GL ACCOUNT level (pools many suppliers,
naturally spans orders of magnitude) — not at the supplier level
(where fixed-price patterns break the assumption).

Scoring
-------
We use Nigrini's MAD score (mean absolute deviation) rather than
chi-square alone. Chi-square is sensitive to sample size — with
10,000 transactions even a tiny deviation is "significant". MAD
gives an intuitive 0–1 scale:

  MAD < 0.006   close conformity
  MAD < 0.012   acceptable conformity
  MAD < 0.015   marginal
  MAD ≥ 0.015   non-conformity → flag

Output
------
BenfordAnalyser.analyse()    → per-GL-account summary DataFrame
BenfordAnalyser.flag_lines() → adds benford_gl_flagged column to line-level df
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist


# Expected Benford probabilities for digits 1–9
BENFORD_EXPECTED = {d: np.log10(1 + 1 / d) for d in range(1, 10)}

MAD_THRESHOLD = 0.015    # Nigrini non-conformity threshold
MIN_OBS       = 300      # minimum transactions per GL account


# ── Helpers ───────────────────────────────────────────────────────────────────

def first_digit(amount: float) -> int | None:
    """Extract the first significant digit from a positive amount."""
    if amount <= 0:
        return None
    s = f"{abs(amount):.10f}".replace(".", "").lstrip("0")
    return int(s[0]) if s else None


def benford_test(amounts: np.ndarray) -> dict:
    """
    Run Benford's Law test on an array of positive amounts.

    Returns a dict with chi2, p_value, mad_score, flagged, n, etc.
    """
    pos    = amounts[amounts > 0]
    n      = len(pos)
    digits = np.array([first_digit(a) for a in pos], dtype=object)
    digits = digits[digits != None].astype(int)

    if len(digits) < MIN_OBS:
        return {
            "chi2": None, "p_value": None, "mad_score": None,
            "flagged": False, "flagged_digit": None,
            "n": n, "sufficient_obs": False,
            "observed_freq": {}, "expected_freq": BENFORD_EXPECTED,
        }

    observed_freq = {d: (digits == d).sum() / len(digits) for d in range(1, 10)}

    # Chi-square statistic (8 degrees of freedom: 9 digits - 1)
    chi2_stat = sum(
        len(digits) * (observed_freq[d] - BENFORD_EXPECTED[d]) ** 2 / BENFORD_EXPECTED[d]
        for d in range(1, 10)
    )
    p_value = 1 - chi2_dist.cdf(chi2_stat, df=8)

    # MAD score (Nigrini) — more robust than chi2 for large n
    mad_score = np.mean([
        abs(observed_freq[d] - BENFORD_EXPECTED[d]) for d in range(1, 10)
    ])

    flagged_digit = max(
        range(1, 10),
        key=lambda d: abs(observed_freq[d] - BENFORD_EXPECTED[d])
    )

    return {
        "chi2":          round(chi2_stat, 4),
        "p_value":       round(p_value, 6),
        "mad_score":     round(mad_score, 6),
        "flagged":       mad_score > MAD_THRESHOLD and n >= MIN_OBS,
        "flagged_digit": flagged_digit,
        "max_deviation": round(
            abs(observed_freq[flagged_digit] - BENFORD_EXPECTED[flagged_digit]), 4
        ),
        "n":             n,
        "sufficient_obs": True,
        "observed_freq": {d: round(v, 4) for d, v in observed_freq.items()},
        "expected_freq": {d: round(v, 4) for d, v in BENFORD_EXPECTED.items()},
    }


# ── Analyser ──────────────────────────────────────────────────────────────────

class BenfordAnalyser:
    """
    Runs Benford's Law tests at the GL account level.

    Usage
    -----
        ba = BenfordAnalyser()
        summary    = ba.analyse(df)      # per-account DataFrame
        flagged_df = ba.flag_lines(df)   # adds benford_gl_flagged per line
    """

    def __init__(
        self,
        group_col:  str = "account_code",
        amount_col: str = "amount_abs",
    ):
        self.group_col  = group_col
        self.amount_col = amount_col
        self._results: dict = {}

    def analyse(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run Benford test for each GL account. Returns summary DataFrame."""
        rows = []
        for gl_code, grp in df.groupby(self.group_col):
            amounts = grp[self.amount_col].dropna().values
            result  = benford_test(amounts)
            self._results[gl_code] = result
            rows.append({
                "account_code":    gl_code,
                "n_transactions":  result["n"],
                "sufficient_obs":  result["sufficient_obs"],
                "chi2":            result["chi2"],
                "p_value":         result["p_value"],
                "mad_score":       result["mad_score"],
                "benford_flagged": result["flagged"],
                "flagged_digit":   result["flagged_digit"],
                "max_deviation":   result.get("max_deviation"),
            })
        return pd.DataFrame(rows).sort_values(
            "mad_score", ascending=False, na_position="last"
        )

    def flag_lines(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds benford_gl_flagged column to each line.
        True if the line's GL account failed the Benford test.
        Lines in a flagged GL account get extra scrutiny — they don't
        individually explain the Benford failure, but they belong to
        a population whose distribution looks manipulated.
        """
        if not self._results:
            self.analyse(df)

        flagged_gls = {
            gl for gl, r in self._results.items() if r.get("flagged", False)
        }
        out = df.copy()
        out["benford_gl_flagged"] = out[self.group_col].isin(flagged_gls)
        return out
