"""
custom_features.py
------------------
Two feature types that can't be hardcoded because they depend on
client data structure:

1. CustomCombosEncoder
   -------------------
   The RarityEncoder has 4 hardcoded column combinations.
   This encoder accepts ANY list of combinations from the config file.

   Example config entry:
     "custom_combos": [
       ["prepared_by", "account_code"],
       ["je_type", "account_code", "cost_centre"],
       ["supplier_id", "account_code", "cost_centre", "je_type"]
     ]

   Each combo produces one rarity column:
     prepared_by__account_code__rarity
     je_type__account_code__cost_centre__rarity
     supplier_id__account_code__cost_centre__je_type__rarity

   Higher rarity = this combination rarely appears in history = more suspicious.

2. RawColumnEncoder
   -----------------
   Frequency-encodes individual raw categorical columns and feeds them
   directly to IsolationForest alongside the engineered features.

   Why? Because rarity encoding collapses information:
     rarity(supplier=V-001, GL=6200) = 0.03  (very common → low rarity)

   But the raw frequency of account_code itself gives iForest a different
   signal: "account 6200 is used 40% of the time; account 1500 is used 0.2%"
   — the model can learn that unusual account codes in general are suspect.

   Example config entry:
     "extra_raw_cols": ["account_code", "cost_centre", "je_type"]

   Each column produces:
     account_code__freq     (proportion of lines using this account)
     cost_centre__freq
     je_type__freq

   These are bounded [0, 1] and safe to feed directly to iForest.
"""

import numpy as np
import pandas as pd
import logging

log = logging.getLogger("anor.features")

EPS      = 1e-9
SMOOTHING = 1.0   # Laplace smoothing


# ── Custom combo rarity encoder ───────────────────────────────────────────────

class CustomCombosEncoder:
    """
    Computes rarity scores for user-specified column combinations.

    Usage
    -----
        encoder = CustomCombosEncoder(custom_combos=[
            ["prepared_by", "account_code"],
            ["je_type", "account_code", "cost_centre"],
        ])
        encoder.fit(historical_df)
        df = encoder.transform(new_df)

    Output column names
    -------------------
        prepared_by__account_code__rarity
        je_type__account_code__cost_centre__rarity
    """

    def __init__(self, custom_combos: list[list[str]] = None):
        self.custom_combos = custom_combos or []
        self._tables: dict[str, pd.Series] = {}
        self._feature_cols: list[str] = []

    @staticmethod
    def _col_name(cols: list[str]) -> str:
        return "__".join(cols) + "__rarity"

    def fit(self, df: pd.DataFrame) -> "CustomCombosEncoder":
        self._tables = {}
        self._feature_cols = []

        for combo in self.custom_combos:
            # Skip combos with columns not in df
            missing = [c for c in combo if c not in df.columns]
            if missing:
                log.warning(
                    "CustomCombosEncoder: skipping combo %s — "
                    "columns not found: %s", combo, missing
                )
                continue

            # Count occurrences and compute smoothed frequency
            counts = df.groupby(combo).size()
            total  = len(df)
            freq   = (counts + SMOOTHING) / (total + SMOOTHING * len(counts))
            name   = self._col_name(combo)
            self._tables[name] = (combo, freq)
            self._feature_cols.append(name)
            log.info(
                "  CustomCombosEncoder: fitted combo %s → %d unique groups",
                combo, len(counts)
            )

        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._tables:
            return df

        out = df.copy()
        baseline = SMOOTHING / (len(df) + SMOOTHING)

        for col_name, (combo, freq) in self._tables.items():
            freq_reset = freq.rename("_freq").reset_index()
            out = out.merge(freq_reset, on=combo, how="left")
            out["_freq"]  = out["_freq"].fillna(baseline)
            out[col_name] = 1.0 - out["_freq"]
            out.drop(columns=["_freq"], inplace=True)

        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    @property
    def feature_columns(self) -> list[str]:
        return list(self._feature_cols)


# ── Raw column frequency encoder ──────────────────────────────────────────────

class RawColumnEncoder:
    """
    Frequency-encodes individual categorical columns.

    Gives IsolationForest direct access to how common each
    categorical value is, without collapsing into a pairwise rarity.

    Usage
    -----
        encoder = RawColumnEncoder(cols=["account_code", "je_type"])
        encoder.fit(df)
        df = encoder.transform(df)

    Output
    ------
        account_code__freq   : proportion of lines with this account code
        je_type__freq        : proportion of lines with this je_type
    """

    def __init__(self, cols: list[str] = None):
        self.cols   = cols or []
        self._freqs: dict[str, pd.Series] = {}

    def fit(self, df: pd.DataFrame) -> "RawColumnEncoder":
        self._freqs = {}
        for col in self.cols:
            if col not in df.columns:
                log.warning(
                    "RawColumnEncoder: column '%s' not in data — skipping", col
                )
                continue
            counts = df[col].value_counts(normalize=True)
            self._freqs[col] = counts
            log.info(
                "  RawColumnEncoder: fitted '%s' → %d unique values",
                col, len(counts)
            )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        global_baseline = 1.0 / max(len(df), 1)

        for col, freq in self._freqs.items():
            if col not in out.columns:
                continue
            out_col = f"{col}__freq"
            out[out_col] = out[col].map(freq).fillna(global_baseline)

        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    @property
    def feature_columns(self) -> list[str]:
        return [f"{c}__freq" for c in self._freqs]


# ── Combined builder ──────────────────────────────────────────────────────────

class CustomFeatureBuilder:
    """
    Convenience wrapper that runs both encoders and collects
    all generated feature column names for passing to score_model.

    Usage
    -----
        builder = CustomFeatureBuilder(
            custom_combos  = config.custom_combos,
            extra_raw_cols = config.extra_raw_cols,
        )
        df = builder.fit_transform(df)
        extra_features = builder.feature_columns
        # Pass extra_features to score_anomalies(df, extra_feature_cols=extra_features)
    """

    def __init__(
        self,
        custom_combos:  list[list[str]] = None,
        extra_raw_cols: list[str]       = None,
    ):
        self.combos_encoder = CustomCombosEncoder(custom_combos or [])
        self.raw_encoder    = RawColumnEncoder(extra_raw_cols or [])

    def fit(self, df: pd.DataFrame) -> "CustomFeatureBuilder":
        self.combos_encoder.fit(df)
        self.raw_encoder.fit(df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self.combos_encoder.transform(df)
        df = self.raw_encoder.transform(df)
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    @property
    def feature_columns(self) -> list[str]:
        return self.combos_encoder.feature_columns + self.raw_encoder.feature_columns
