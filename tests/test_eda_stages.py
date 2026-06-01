import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eda.explorer import GLExplorer
from src.config.schema_config import PipelineConfig


def _mini_df():
    rows = []
    for i in range(20):
        is_outlier = i >= 16
        rows.append({
            "amount": 5000 if is_outlier else 100 + i,
            "amount_abs": 5000 if is_outlier else 100 + i,
            "account_code": "7000" if is_outlier else "6000",
            "cost_centre": "CC9" if is_outlier else "CC1",
            "supplier_id": "S9" if is_outlier else "S1",
            "supplier_name": "Globex" if is_outlier else "Acme",
            "prepared_by": "u9" if is_outlier else "u1",
            "rule_breach_count": 1 if is_outlier else 0,
            "duplicate_flag": bool(is_outlier),
            "supplier_gl_rarity": 0.9 if is_outlier else 0.1,
            "ml_anomaly_score": 0.9 if is_outlier else 0.1,
            "ml_anomaly_percentile": 1.0 if is_outlier else i / 20,
        })
    return pd.DataFrame(rows)


def test_eda_labels_builtin_combo_as_already_covered():
    exp = GLExplorer(stage="raw")
    suggestions = exp.suggest(_mini_df())
    builtin = [s for s in suggestions if s["feature"] == "supplier_gl_rarity"]
    assert builtin
    assert builtin[0]["status"] == "already_builtin"


def test_eda_does_not_suggest_model_outputs_as_features():
    exp = GLExplorer(stage="scored")
    suggestions = exp.suggest(_mini_df())
    features = {s["feature"] for s in suggestions}
    assert "ml_anomaly_score" not in features
    assert "ml_anomaly_percentile" not in features


def test_config_patch_only_contains_candidates():
    exp = GLExplorer(stage="raw", config=PipelineConfig())
    suggestions = [
        {"type": "interaction_rarity", "status": "candidate", "columns": ["cost_centre", "prepared_by"]},
        {"type": "interaction_rarity", "status": "already_builtin", "columns": ["supplier_id", "account_code"]},
        {"type": "frequency_encoding", "status": "candidate", "column": "source_system"},
    ]
    patch = exp.suggested_config_patch(suggestions)
    assert patch["custom_combos"] == [["cost_centre", "prepared_by"]]
    assert patch["extra_raw_cols"] == ["source_system"]


def test_featured_stage_has_deterministic_risk_proxy_profile():
    exp = GLExplorer(stage="featured")
    report = exp.report(_mini_df().drop(columns=["ml_anomaly_score", "ml_anomaly_percentile"]))
    risk_profile = report["risk_profile"]
    assert not risk_profile.empty
    assert set(risk_profile["risk_band"]).issuperset({"RuleHigh", "RuleLow"})
    assert set(risk_profile["profile_source"]) == {"deterministic_rule_proxy"}


def test_scored_stage_uses_ml_percentile_proxy_when_final_band_missing():
    exp = GLExplorer(stage="scored")
    report = exp.report(_mini_df())
    risk_profile = report["risk_profile"]
    assert not risk_profile.empty
    assert {"High", "Medium", "Low"}.intersection(set(risk_profile["risk_band"]))
    assert set(risk_profile["profile_source"]) == {"ml_anomaly_percentile_proxy"}
