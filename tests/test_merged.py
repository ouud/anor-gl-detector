"""
tests/test_merged.py
Run: pytest tests/test_merged.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd
import pytest
from src.cleaning.clean_gl import (
    clean_amount, normalize_supplier_name, clean_gl_data,
    standardize_column_names, apply_column_aliases
)
from src.features.cohort_stats import CohortStatistics
from src.features.rarity_encoder import RarityEncoder
from src.features.time_flags import add_time_flags
from src.features.control_flags import add_control_flags
from src.rules.rule_engine import apply_rules
from src.dedupe.dedupe_engine import (
    detect_exact_duplicates, detect_near_duplicates, apply_dedupe_checks
)
from src.reporting.export_report import assign_risk_band, generate_reason


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def base_df():
    """Minimal clean GL DataFrame for testing."""
    return pd.DataFrame({
        "journal_id":              ["JE-001", "JE-002", "JE-003"],
        "journal_line_id":         ["1", "2", "3"],
        "posting_date":            pd.to_datetime(["2026-04-15", "2026-04-16", "2026-04-30"]),
        "posting_time":            ["10:00", "23:45", "08:00"],
        "period":                  ["2026-04"] * 3,
        "account_code":            ["6200", "6200", "6400"],
        "account_name":            ["Office Consumables"] * 2 + ["Freight"],
        "cost_centre":             ["CC-CORP", "CC-CORP", "CC-OPS"],
        "task_code":               ["T-100", "T-100", "T-200"],
        "supplier_id":             ["V-001", "V-001", "V-002"],
        "supplier_name":           ["Office National", "Office National", "Acme Logistics"],
        "normalized_supplier_name":["OFFICE NATIONAL", "OFFICE NATIONAL", "ACME LOGISTICS"],
        "invoice_number":          ["INV-001", "INV-002", "INV-003"],
        "invoice_date":            pd.to_datetime(["2026-04-10", "2026-04-12", "2026-04-14"]),
        "description":             ["Office supplies", "", "Freight charge"],
        "amount":                  [487.0, 50000.0, 4287500.0],
        "amount_abs":              [487.0, 50000.0, 4287500.0],
        "debit_credit":            ["DR", "DR", "DR"],
        "je_type":                 ["AP", "MANUAL", "AP"],
        "prepared_by":             ["U-AP01", "U-FIN01", "U-AP02"],
        "approved_by":             ["U-MGR01", "U-FIN01", "U-MGR01"],  # JE-002 SoD breach
        "source_system":           ["ORACLE"] * 3,
        "entry_id":                [1, 2, 3],
    })


# ── clean_gl ──────────────────────────────────────────────────────────────────

class TestCleanGL:

    def test_clean_amount_brackets(self):
        assert clean_amount("(1,000)") == -1000.0

    def test_clean_amount_dollar(self):
        assert clean_amount("$1,234.56") == 1234.56

    def test_clean_amount_nan(self):
        assert clean_amount(None) == 0.0

    def test_normalize_supplier_pty_ltd(self):
        assert normalize_supplier_name("Acme Pty Ltd") == "ACME"

    def test_normalize_supplier_limited(self):
        assert normalize_supplier_name("Pinnacle Consulting Limited") == "PINNACLE CONSULTING"

    def test_normalize_no_mid_word_strip(self):
        # "Britltd" should NOT become "BRIT" — regex only strips at end
        result = normalize_supplier_name("Britltd")
        assert result == "BRITLTD"

    def test_column_alias_oracle(self):
        df = pd.DataFrame({"GL_Date": ["2026-04-01"], "Entered_By": ["user1"], "Amount": [100]})
        df2 = standardize_column_names(df)
        df2 = apply_column_aliases(df2)
        assert "posting_date" in df2.columns
        assert "prepared_by" in df2.columns

    def test_clean_gl_data_full(self):
        df = pd.DataFrame({
            "Posting Date": ["15/04/2026"],
            "Account Code": ["6200"],
            "Cost Centre":  ["CC-CORP"],
            "Amount":       ["$1,234.00"],
            "Supplier Name":["Acme Pty Ltd"],
        })
        out = clean_gl_data(df)
        assert out["amount"].iloc[0] == 1234.0
        assert out["normalized_supplier_name"].iloc[0] == "ACME"
        assert "entry_id" in out.columns


# ── cohort_stats ──────────────────────────────────────────────────────────────

class TestCohortStats:

    def test_zscore_computed(self, base_df):
        cs = CohortStatistics()
        out = cs.fit_transform(base_df)
        assert "log_amount_zscore" in out.columns
        assert out["log_amount_zscore"].notna().all()

    def test_extreme_amount_high_risk(self):
        """Need a realistic cohort size — 3 rows is too sparse for a reliable z-score."""
        np.random.seed(0)
        normal_amounts = np.random.lognormal(mean=6, sigma=0.4, size=50).tolist()
        amounts = normal_amounts + [4_000_000.0]   # one extreme outlier
        df = pd.DataFrame({
            "account_code": ["6400"] * 51,
            "cost_centre":  ["CC-OPS"] * 51,
            "amount_abs":   amounts,
        })
        cs = CohortStatistics(group_cols=["account_code", "cost_centre"], amount_col="amount_abs")
        out = cs.fit_transform(df)
        assert out.iloc[-1]["amount_risk"] == "high"

    def test_no_nan_in_output(self, base_df):
        cs = CohortStatistics()
        out = cs.fit_transform(base_df)
        assert out["log_amount_zscore"].notna().all()


# ── rarity_encoder ────────────────────────────────────────────────────────────

class TestRarityEncoder:

    def test_rarity_bounded(self, base_df):
        re = RarityEncoder()
        out = re.fit_transform(base_df)
        for col in ["supplier_gl_rarity", "supplier_cc_rarity", "gl_cc_rarity"]:
            assert out[col].between(0, 1).all()

    def test_rare_combo_high_rarity(self):
        """With a large training set the unseen-combo baseline rarity is high."""
        np.random.seed(0)
        n = 200
        df = pd.DataFrame({
            "supplier_id":  ["V-001"] * n,
            "account_code": ["6200"] * n,
            "cost_centre":  ["CC-CORP"] * n,
            "amount_abs":   np.random.lognormal(6, 1, n),
            "prepared_by":  ["U-AP01"] * n,
        })
        re = RarityEncoder()
        re.fit(df)
        new = df.copy()
        new["supplier_id"] = "V-UNSEEN-999"
        out = re.transform(new)
        assert (out["supplier_gl_rarity"] > 0.9).all()


# ── time_flags ────────────────────────────────────────────────────────────────

class TestTimeFlags:

    def test_after_hours_flagged(self, base_df):
        out = add_time_flags(base_df)
        # JE-002 posted at 23:45
        assert out.loc[1, "is_after_hours"] == 1

    def test_business_hours_not_flagged(self, base_df):
        out = add_time_flags(base_df)
        assert out.loc[0, "is_after_hours"] == 0

    def test_sod_flagged(self, base_df):
        out = add_time_flags(base_df)
        # JE-002 same preparer and approver
        assert out.loc[1, "is_same_user_approve"] == 1

    def test_month_end_correct(self):
        """
        PERIOD_END_WINDOW = 3 means last 3 days.
        April has 30 days: days 28, 29, 30 are period-end.
        Day 27 (30-27=3, NOT < 3) is NOT period-end.
        """
        df = pd.DataFrame({
            "posting_date":  pd.to_datetime(["2026-04-27", "2026-04-30"]),
            "posting_time":  ["10:00", "10:00"],
            "invoice_date":  pd.to_datetime(["2026-04-25", "2026-04-25"]),
            "prepared_by":   ["U-A", "U-A"],
            "approved_by":   ["U-B", "U-B"],
            "je_type":       ["AP", "AP"],
            "description":   ["x", "y"],
        })
        out = add_time_flags(df)
        assert out.loc[0, "is_period_end"] == 0   # 27 Apr: 30-27=3, NOT < 3
        assert out.loc[1, "is_period_end"] == 1   # 30 Apr: last day


# ── control_flags ─────────────────────────────────────────────────────────────

class TestControlFlags:

    def test_round_dollar(self):
        df = pd.DataFrame({"amount": [50000.0, 487.0, 10001.0]})
        out = add_control_flags(df)
        assert out.loc[0, "is_round_dollar"] == 1
        assert out.loc[1, "is_round_dollar"] == 0

    def test_threshold_proximity(self):
        df = pd.DataFrame({"amount": [2499.0, 100.0]})
        out = add_control_flags(df, approval_limits=[2500])
        assert out.loc[0, "threshold_proximity"] > 0
        assert out.loc[1, "threshold_proximity"] == 0


# ── rule_engine ───────────────────────────────────────────────────────────────

class TestRuleEngine:

    def test_sod_rule(self, base_df):
        out = apply_rules(add_time_flags(base_df))
        assert out.loc[1, "rule_same_preparer_approver"] == True

    def test_manual_keyword(self, base_df):
        df = base_df.copy()
        df.loc[0, "description"] = "MANUAL ADJUSTMENT"
        out = apply_rules(df)
        assert out.loc[0, "rule_manual_keyword"] == True

    def test_breach_count_aggregated(self, base_df):
        out = apply_rules(add_time_flags(base_df))
        # JE-002 has SoD breach + empty description + after-hours
        assert out.loc[1, "rule_breach_count"] >= 2


# ── dedupe ────────────────────────────────────────────────────────────────────

class TestDedupe:

    def test_exact_duplicate_flagged(self):
        df = pd.DataFrame({
            "normalized_supplier_name": ["ACME", "ACME"],
            "account_code":             ["6400", "6400"],
            "cost_centre":              ["CC-OPS", "CC-OPS"],
            "posting_date":             pd.to_datetime(["2026-04-10", "2026-04-10"]),
            "amount_abs":               [1000.0, 1000.0],
            "invoice_number":           ["INV-1", "INV-1"],
            "supplier_id":              ["V-1", "V-1"],
            "je_type":                  ["AP", "AP"],
        })
        out = detect_exact_duplicates(df)
        assert out["dup_exact"].all()

    def test_near_duplicate_flagged(self):
        df = pd.DataFrame({
            "normalized_supplier_name": ["ACME", "ACME"],
            "account_code":             ["6400", "6400"],
            "posting_date":             pd.to_datetime(["2026-04-10", "2026-04-12"]),
            "amount_abs":               [1000.0, 1005.0],   # within 1%
            "invoice_number":           ["INV-A", "INV-B"],
            "supplier_id":              ["V-1", "V-1"],
            "je_type":                  ["AP", "AP"],
            "cost_centre":              ["CC-OPS", "CC-OPS"],
        })
        out = detect_near_duplicates(df)
        assert out["dup_near"].any()

    def test_apply_dedupe_adds_flag(self, base_df):
        out = apply_dedupe_checks(base_df)
        assert "duplicate_flag" in out.columns


# ── reporting ─────────────────────────────────────────────────────────────────

class TestReporting:

    def test_risk_band_assigned(self, base_df):
        df = base_df.copy()
        df["ml_anomaly_percentile"] = [0.5, 0.95, 0.99]
        df["rule_breach_count"]     = [0, 2, 3]
        df["duplicate_flag"]        = [False, False, True]
        out = assign_risk_band(df)
        assert "risk_band" in out.columns
        assert out.loc[2, "risk_band"] == "High"   # duplicate always High

    def test_generate_reason_not_empty(self, base_df):
        df = base_df.copy()
        df["ml_anomaly_percentile"] = [0.5, 0.95, 0.99]
        df["rule_breach_count"]     = [0, 2, 3]
        df["duplicate_flag"]        = [False, False, True]
        df["duplicate_reason"]      = ["", "", "Exact duplicate."]
        df = assign_risk_band(df)
        reasons = df.apply(generate_reason, axis=1)
        assert reasons.str.len().gt(0).all()
