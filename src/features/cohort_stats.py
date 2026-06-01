"""
cohort_stats.py
---------------
Per-cohort (GL account × cost centre) statistics.

Key design choices vs a naive z-score
--------------------------------------
1. Log-space  : GL amounts are right-skewed / lognormal.
                Taking log() before computing stats gives a more
                symmetric distribution and makes the z-score meaningful.

2. Median/MAD : Uses median + MAD (median absolute deviation) instead
                of mean + std.  A single $4M outlier can inflate std
                enough that the next $400k entry looks "normal".
                Median and MAD are resistant to that contamination.

3. Fallback   : Cohorts with < MIN_OBS observations get flagged
                cohort_is_sparse=True.  The ML model can weight these
                differently — a z-score from 6 observations is not
                statistically reliable.
"""

import numpy as np
import pandas as pd

MIN_OBS   = 10
HIGH_Z    = 4.0
MED_Z     = 2.5
EPS       = 1e-9
MAD_SCALE = 1.4826    # makes MAD consistent with std under normality


class CohortStatistics:

    def __init__(
        self,
        group_cols: list[str] = ("account_code", "cost_centre"),
        amount_col: str = "amount_abs",
        min_obs: int = MIN_OBS,
    ):
        self.group_cols = list(group_cols)
        self.amount_col = amount_col
        self.min_obs    = min_obs
        self.stats_     = None

    def fit(self, df: pd.DataFrame) -> "CohortStatistics":
        work = df[df[self.amount_col] > 0].copy()
        work["_log"] = np.log(work[self.amount_col] + EPS)

        self.stats_ = (
            work.groupby(self.group_cols)["_log"]
            .agg(
                cohort_log_median="median",
                cohort_log_mad=lambda x: (
                    np.median(np.abs(x - np.median(x))) * MAD_SCALE
                ),
                cohort_mean="mean",
                cohort_n="count",
            )
            .reset_index()
        )
        self.stats_["cohort_log_mad"]    = self.stats_["cohort_log_mad"].clip(lower=EPS)
        self.stats_["cohort_is_sparse"]  = self.stats_["cohort_n"] < self.min_obs
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.stats_ is None:
            raise RuntimeError("Call fit() first.")
        out = df.copy()
        out["_log"] = np.log(out[self.amount_col].abs() + EPS)
        out = out.merge(self.stats_, on=self.group_cols, how="left")

        # Fallback for unknown cohorts
        global_median = out["_log"].median()
        global_mad    = max(
            (np.abs(out["_log"] - global_median)).median() * MAD_SCALE, EPS
        )
        out["cohort_log_median"] = out["cohort_log_median"].fillna(global_median)
        out["cohort_log_mad"]    = out["cohort_log_mad"].fillna(global_mad)
        out["cohort_mean"]       = out["cohort_mean"].fillna(out[self.amount_col].median())
        out["cohort_n"]          = out["cohort_n"].fillna(0).astype(int)
        out["cohort_is_sparse"]  = out["cohort_is_sparse"].fillna(True)

        out["log_amount_zscore"] = (
            (out["_log"] - out["cohort_log_median"]) / out["cohort_log_mad"]
        )
        out["amount_risk"] = "normal"
        out.loc[out["log_amount_zscore"].abs() > MED_Z, "amount_risk"] = "medium"
        out.loc[out["log_amount_zscore"].abs() > HIGH_Z, "amount_risk"] = "high"
        out.drop(columns=["_log"], inplace=True)
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
