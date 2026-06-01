"""
rarity_encoder.py
-----------------
Frequency-encodes high-cardinality categorical combinations as rarity scores.

Why rarity instead of raw frequency count?
-------------------------------------------
Raw count: supplier A appears 500 times → count = 500
Rarity:    supplier A appears 500 times → rarity ≈ 0.03 (very common, low risk)
           supplier B appears 2 times   → rarity ≈ 0.98 (very rare, high risk)

Rarity is bounded [0, 1] and scale-invariant — exactly what IsolationForest needs.
Raw counts are unbounded and dataset-size-dependent.

Features produced
-----------------
supplier_gl_rarity        : how often does this supplier use this GL account?
supplier_cc_rarity        : how often does this supplier post to this cost centre?
gl_cc_rarity              : how often does this GL × CC pair appear?
user_amount_band_rarity   : how often does this user post in this $ band?
"""

import numpy as np
import pandas as pd

AMOUNT_BANDS = [0, 1_000, 5_000, 20_000, 100_000, np.inf]
BAND_LABELS  = ["<1k", "1k-5k", "5k-20k", "20k-100k", ">100k"]


class RarityEncoder:

    def __init__(self, smoothing: float = 1.0):
        self.smoothing = smoothing
        self._tables: dict[str, pd.Series] = {}

    def _fit_combo(self, df: pd.DataFrame, cols: list[str], name: str) -> None:
        counts = df.groupby(cols).size()
        total  = len(df)
        freq   = (counts + self.smoothing) / (total + self.smoothing * len(counts))
        self._tables[name] = freq

    def _transform_combo(self, df, cols, name, out_col):
        freq = self._tables[name].rename("_freq").reset_index()
        out  = df.merge(freq, on=cols, how="left")
        baseline = self.smoothing / (len(df) + self.smoothing)
        out["_freq"] = out["_freq"].fillna(baseline)
        out[out_col] = 1.0 - out["_freq"]
        out.drop(columns=["_freq"], inplace=True)
        return out

    def fit(self, df: pd.DataFrame) -> "RarityEncoder":
        work = df.copy()
        work["_band"] = pd.cut(
            work["amount_abs"], bins=AMOUNT_BANDS, labels=BAND_LABELS, right=False
        ).astype(str)
        self._fit_combo(work, ["supplier_id", "account_code"],  "supplier_gl")
        self._fit_combo(work, ["supplier_id", "cost_centre"],   "supplier_cc")
        self._fit_combo(work, ["account_code", "cost_centre"],  "gl_cc")
        self._fit_combo(work, ["prepared_by",  "_band"],        "user_band")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._tables:
            raise RuntimeError("Call fit() first.")
        out = df.copy()
        out["_band"] = pd.cut(
            out["amount_abs"], bins=AMOUNT_BANDS, labels=BAND_LABELS, right=False
        ).astype(str)
        out = self._transform_combo(out, ["supplier_id", "account_code"], "supplier_gl", "supplier_gl_rarity")
        out = self._transform_combo(out, ["supplier_id", "cost_centre"],  "supplier_cc", "supplier_cc_rarity")
        out = self._transform_combo(out, ["account_code", "cost_centre"], "gl_cc",       "gl_cc_rarity")
        out = self._transform_combo(out, ["prepared_by",  "_band"],       "user_band",   "user_amount_band_rarity")
        out.drop(columns=["_band"], inplace=True)
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
