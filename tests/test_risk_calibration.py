"""
test_risk_calibration.py
------------------------
Calibration tests for the refactored risk banding in
src.reporting.export_report.assign_risk_band.

These guard the four problems the refactor targets:
  1. A high-prevalence weak signal (weekend posting) on its own must NOT
     reach High.
  2. Data-quality flags (missing mapping / unknown direction) must NOT
     inflate the risk band.
  3. Duplicate escalation must respect the graded duplicate_risk_level
     instead of forcing every duplicate to High.
  4. On a population with planted ground-truth anomalies, the High band
     must be both precise and proportionate (not a quarter of the file).
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd

from src.reporting.export_report import (
    assign_risk_band,
    STRONG_RULES,
    WEAK_RULES,
    DATA_QUALITY_RULES,
)
from src.models.score_model import score_anomalies

# Every column assign_risk_band may read, defaulted to a benign value.
_ALL_RULE_COLS = STRONG_RULES + WEAK_RULES + DATA_QUALITY_RULES + [
    "rule_batch_unbalanced",
    "rule_accounting_equation_unbalanced",
    "rule_complex_journal_structure",
    "rule_high_risk_journal_pair",
    "rule_rare_journal_pair",
    "rule_unknown_journal_pair",
]


def _rows(n: int, **overrides) -> pd.DataFrame:
    """Build n benign rows; override any column with a scalar or list."""
    data = {"ml_anomaly_percentile": [0.5] * n,
            "duplicate_flag": [False] * n,
            "duplicate_risk_level": [""] * n,
            "batch_mapping_missing_count": [0] * n}
    for c in _ALL_RULE_COLS:
        data[c] = [False] * n
    for k, v in overrides.items():
        data[k] = v if isinstance(v, list) else [v] * n
    return pd.DataFrame(data)


# ── 1. Weak signals do not over-escalate ──────────────────────────────────────

def test_weekend_posting_alone_is_not_high():
    df = _rows(1, ml_anomaly_percentile=0.5, rule_weekend_posting=True)
    out = assign_risk_band(df)
    assert out.loc[0, "risk_band"] != "High"


def test_three_weak_signals_still_not_high():
    df = _rows(1, ml_anomaly_percentile=0.6,
               rule_weekend_posting=True,
               rule_after_hours=True,
               rule_short_description=True)
    out = assign_risk_band(df)
    # Three weak flags + median-ish ML should not reach High on their own.
    assert out.loc[0, "risk_band"] != "High"


# ── 2. Data-quality flags are surfaced, not scored ────────────────────────────

def test_data_quality_only_line_is_not_escalated():
    df = _rows(1, ml_anomaly_percentile=0.5,
               rule_incomplete_account_mapping=True,
               rule_unknown_posting_direction=True,
               rule_missing_task=True)
    out = assign_risk_band(df)
    assert out.loc[0, "risk_band"] == "Low"
    assert out.loc[0, "data_quality_issue_count"] == 3
    assert "rule_incomplete_account_mapping" in out.loc[0, "data_quality_flags"]


def test_data_quality_flags_do_not_change_risk_score():
    clean = assign_risk_band(_rows(1, ml_anomaly_percentile=0.7))
    dirty = assign_risk_band(_rows(1, ml_anomaly_percentile=0.7,
                                   rule_incomplete_account_mapping=True,
                                   rule_missing_cost_centre=True))
    assert clean.loc[0, "risk_score"] == dirty.loc[0, "risk_score"]


def test_data_quality_count_is_not_model_feature_signal():
    df = _rows(100)
    df["rule_breach_count"] = [0] * 99 + [2]
    df["risk_rule_breach_count"] = [0] * 100
    df["rule_incomplete_account_mapping"] = [False] * 99 + [True]
    df["rule_unknown_posting_direction"] = [False] * 99 + [True]

    out = assign_risk_band(score_anomalies(df, contamination=0.03))

    assert out.loc[99, "data_quality_issue_count"] == 2
    assert out.loc[99, "risk_band"] == "Low"


# ── 3. Graded duplicate escalation ────────────────────────────────────────────

def test_high_risk_duplicate_reaches_high():
    df = _rows(1, ml_anomaly_percentile=0.4,
               duplicate_flag=True, duplicate_risk_level="high")
    assert assign_risk_band(df).loc[0, "risk_band"] == "High"


def test_low_risk_duplicate_is_not_forced_high():
    # e.g. a legitimate instalment / credit-note pair downgraded by the
    # dedupe engine to a low duplicate_risk_level.
    df = _rows(1, ml_anomaly_percentile=0.4,
               duplicate_flag=True, duplicate_risk_level="low")
    assert assign_risk_band(df).loc[0, "risk_band"] != "High"


def test_medium_duplicate_reaches_at_least_medium():
    df = _rows(1, ml_anomaly_percentile=0.2,
               duplicate_flag=True, duplicate_risk_level="medium")
    assert assign_risk_band(df).loc[0, "risk_band"] in {"Medium", "High"}


def test_duplicate_without_level_falls_back_to_high():
    # Backward-compatible behaviour when no graded level is present.
    df = _rows(1, ml_anomaly_percentile=0.4, duplicate_flag=True)
    df = df.drop(columns=["duplicate_risk_level"])
    assert assign_risk_band(df).loc[0, "risk_band"] == "High"


# ── 4. Batch imbalance escalation is gated on mapping completeness ─────────────

def test_batch_imbalance_with_complete_mapping_is_high():
    df = _rows(1, ml_anomaly_percentile=0.3,
               rule_batch_unbalanced=True, batch_mapping_missing_count=0)
    assert assign_risk_band(df).loc[0, "risk_band"] == "High"


def test_batch_imbalance_with_missing_mapping_is_not_forced_high():
    df = _rows(1, ml_anomaly_percentile=0.3,
               rule_batch_unbalanced=True, batch_mapping_missing_count=2)
    assert assign_risk_band(df).loc[0, "risk_band"] != "High"


# ── 5. Population-level precision and proportionality ──────────────────────────

def _planted_population(seed: int = 7) -> pd.DataFrame:
    """
    90 benign lines + 10 genuinely anomalous lines, with a ground-truth
    label column `_truth`. Benign lines carry only routine weak signals and
    data-quality noise; anomalous lines carry strong control breaches.
    """
    rng = np.random.default_rng(seed)
    benign = _rows(90,
                   ml_anomaly_percentile=list(rng.uniform(0.0, 0.9, 90)),
                   # routine weekend/after-hours noise on ~35% of lines
                   rule_weekend_posting=list(rng.random(90) < 0.35),
                   rule_after_hours=list(rng.random(90) < 0.10),
                   # imperfect COA coverage: data-quality noise on ~25%
                   rule_incomplete_account_mapping=list(rng.random(90) < 0.25))
    benign["_truth"] = 0

    anomalous = _rows(10,
                      ml_anomaly_percentile=list(rng.uniform(0.85, 1.0, 10)),
                      rule_same_preparer_approver=[True] * 5 + [False] * 5,
                      rule_manual_keyword=[False] * 5 + [True] * 5,
                      duplicate_flag=[True] * 4 + [False] * 6,
                      duplicate_risk_level=["high"] * 4 + [""] * 6,
                      rule_high_risk_journal_pair=[True] * 3 + [False] * 7)
    anomalous["_truth"] = 1

    return pd.concat([benign, anomalous], ignore_index=True)


def test_high_band_is_proportionate_and_precise():
    pop = _planted_population()
    out = assign_risk_band(pop)

    high = out["risk_band"].eq("High")
    high_rate = high.mean()
    # Proportionality: High should be a minority of the file, not ~26%.
    assert high_rate <= 0.15, f"High band too large: {high_rate:.0%}"

    # Precision@High: of the lines flagged High, most should be true anomalies.
    if high.sum():
        precision = out.loc[high, "_truth"].mean()
        assert precision >= 0.80, f"precision@High too low: {precision:.0%}"

    # Recall sanity: the strong-signal anomalies should mostly be caught.
    caught = out.loc[out["_truth"].eq(1), "risk_band"].isin(["High", "Medium"]).mean()
    assert caught >= 0.80, f"recall on planted anomalies too low: {caught:.0%}"
