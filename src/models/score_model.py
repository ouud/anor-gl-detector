"""
score_model.py
--------------
Isolation Forest anomaly scoring.

The model is intentionally only one layer of the review prioritisation stack:
deterministic controls and duplicate gates still drive the hard escalation
logic in reporting. This scorer provides a relative anomaly percentile from
the engineered transaction features.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

log = logging.getLogger("anor.model")


FEATURE_COLUMNS = [
    # Amount
    "log_amount",
    "log_amount_zscore",
    "is_negative",
    # Rarity
    "supplier_gl_rarity",
    "supplier_cc_rarity",
    "gl_cc_rarity",
    "user_amount_band_rarity",
    # Time
    "hour_of_day",
    "day_of_week",
    "is_after_hours",
    "is_weekend",
    "is_period_end",
    "days_since_invoice",
    # Control
    "is_same_user_approve",
    "is_manual_je",
    "is_reversal",
    "is_no_description",
    "round_dollar_score",
    "is_round_dollar",
    "threshold_proximity",
    "is_near_threshold",
    # Supplier-level (KDE / fixed-price / z-score)
    "supplier_anomaly_score",
    "supplier_anomaly_flag",
    # Benford
    "benford_gl_flagged",
    # Description
    "description_length",
    # Accounting-aware controls
    "standard_debit_amount",
    "standard_credit_amount",
    "signed_amount_standard",
    "batch_balance_diff",
    "batch_line_count",
    "debit_gl_count",
    "credit_gl_count",
    "journal_pair_count",
    "batch_equation_diff",
    "journal_pair_rarity_max",
    "journal_pair_rarity_mean",
    "journal_pair_unknown_count",
    "journal_pair_high_risk_count",
    "rule_batch_unbalanced",
    "rule_accounting_equation_unbalanced",
    "rule_complex_journal_structure",
    "rule_rare_journal_pair",
    "rule_unknown_journal_pair",
    "rule_high_risk_journal_pair",
    # Risk-only deterministic rule count. Data-quality flags are kept out so
    # missing reference data does not become an ML anomaly signal.
    "risk_rule_breach_count",
]


def _validate_contamination(value: float) -> float:
    try:
        contamination = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("contamination must be a numeric value") from exc
    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be in the range (0, 0.5]")
    return contamination


def score_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.03,
    n_estimators: int = 300,
    scale: bool = True,
    random_state: int = 42,
    extra_feature_cols: list[str] | None = None,
    train_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Fit IsolationForest and assign anomaly scores.

    Parameters
    ----------
    extra_feature_cols:
        Additional feature columns to include alongside the standard
        ``FEATURE_COLUMNS``.
    train_df:
        Optional historical baseline feature DataFrame. If supplied,
        IsolationForest is fitted on ``train_df`` and scores ``df``.

    Adds
    ----
    ml_anomaly_score:
        Higher means more anomalous.
    ml_anomaly_rank:
        1 means most anomalous.
    ml_anomaly_percentile:
        1.0 means most anomalous in the scored population.
    """
    contamination = _validate_contamination(contamination)
    out = df.copy()
    train = train_df.copy() if train_df is not None else out.copy()

    all_feature_cols = list(FEATURE_COLUMNS)
    for col in extra_feature_cols or []:
        if col not in all_feature_cols:
            all_feature_cols.append(col)

    # Backward compatibility for older frames/tests that only have the legacy
    # all-rules count. New pipeline frames should already provide risk-only.
    for frame in (out, train):
        if "risk_rule_breach_count" not in frame.columns and "rule_breach_count" in frame.columns:
            frame["risk_rule_breach_count"] = frame["rule_breach_count"]

    for frame_name, frame in (("score", out), ("train", train)):
        missing = [c for c in all_feature_cols if c not in frame.columns]
        if missing:
            log.debug(
                "score_anomalies: filling %d missing %s feature cols with 0: %s",
                len(missing),
                frame_name,
                missing,
            )
        for col in missing:
            frame[col] = 0

    X_train = train[all_feature_cols].fillna(0).to_numpy(dtype=float)
    X_score = out[all_feature_cols].fillna(0).to_numpy(dtype=float)

    if len(X_train) == 0:
        out["ml_anomaly_score"] = 0.0
        out["ml_anomaly_rank"] = 1.0
        out["ml_anomaly_percentile"] = 0.0
        out.attrs["features_used"] = len(all_feature_cols)
        return out

    if scale:
        scaler = StandardScaler().fit(X_train)
        X_train = scaler.transform(X_train)
        X_score = scaler.transform(X_score)

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(X_train)

    out["ml_anomaly_score"] = -model.score_samples(X_score)
    out["ml_anomaly_rank"] = out["ml_anomaly_score"].rank(
        ascending=False,
        method="dense",
    )
    out["ml_anomaly_percentile"] = out["ml_anomaly_score"].rank(pct=True)
    out.attrs["features_used"] = len(all_feature_cols)

    return out
