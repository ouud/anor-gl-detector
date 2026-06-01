"""
tests/test_supplier_benford.py
Run: pytest tests/test_supplier_benford.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd
import pytest
from src.features.supplier_profile import SupplierProfiler
from src.features.benford import BenfordAnalyser, benford_test, first_digit


# ── SupplierProfiler ──────────────────────────────────────────────────────────

class TestSupplierProfiler:

    def test_fixed_price_detected(self):
        """Supplier with two fixed price points → archetype = fixed_price."""
        df = pd.DataFrame({
            "supplier_id": ["V-CLEAN"] * 40,
            "amount_abs":  [2490.0] * 20 + [3150.0] * 20,
        })
        sp = SupplierProfiler()
        sp.fit(df)
        assert sp._profiles["V-CLEAN"].archetype == "fixed_price"
        assert len(sp._profiles["V-CLEAN"].cluster_centres) == 2

    def test_fixed_price_new_amount_flagged(self):
        """A never-before-seen amount for a fixed-price supplier → flag."""
        df = pd.DataFrame({
            "supplier_id": ["V-CLEAN"] * 40,
            "amount_abs":  [2490.0] * 20 + [3150.0] * 20,
        })
        sp = SupplierProfiler()
        sp.fit(df)
        new = pd.DataFrame([{"supplier_id": "V-CLEAN", "amount_abs": 8000.0}])
        out = sp.score(new)
        assert out["supplier_anomaly_flag"].iloc[0] == True

    def test_fixed_price_known_amount_not_flagged(self):
        """Amount within 2% of a cluster centre → no flag."""
        df = pd.DataFrame({
            "supplier_id": ["V-CLEAN"] * 40,
            "amount_abs":  [2490.0] * 20 + [3150.0] * 20,
        })
        sp = SupplierProfiler()
        sp.fit(df)
        new = pd.DataFrame([{"supplier_id": "V-CLEAN", "amount_abs": 2495.0}])
        out = sp.score(new)
        assert out["supplier_anomaly_flag"].iloc[0] == False

    def test_kde_extreme_outlier_flagged(self):
        """
        KDE: an amount many orders of magnitude above history → flagged.
        Needs >= MIN_OBS_KDE (30) observations to trigger KDE archetype.
        """
        np.random.seed(0)
        normal = np.random.lognormal(mean=8, sigma=0.3, size=60)
        df = pd.DataFrame({
            "supplier_id": ["V-IT"] * 60,
            "amount_abs":  normal,
        })
        sp = SupplierProfiler()
        sp.fit(df)
        assert sp._profiles["V-IT"].archetype == "narrow_range"

        new = pd.DataFrame([{"supplier_id": "V-IT", "amount_abs": 5_000_000.0}])
        out = sp.score(new)
        assert out["supplier_anomaly_flag"].iloc[0] == True

    def test_kde_normal_amount_not_flagged(self):
        """An amount on the density peak → no flag."""
        np.random.seed(0)
        normal = np.random.lognormal(mean=8, sigma=0.3, size=60)
        df = pd.DataFrame({
            "supplier_id": ["V-IT"] * 60,
            "amount_abs":  normal,
        })
        sp = SupplierProfiler()
        sp.fit(df)
        # Use the mean of the training data — should sit near the peak
        mean_amt = float(normal.mean())
        new = pd.DataFrame([{"supplier_id": "V-IT", "amount_abs": mean_amt}])
        out = sp.score(new)
        assert out["supplier_anomaly_flag"].iloc[0] == False

    def test_unknown_supplier_no_crash(self):
        df = pd.DataFrame({"supplier_id": ["V-A"], "amount_abs": [100.0]})
        sp = SupplierProfiler()
        sp.fit(df)
        new = pd.DataFrame([{"supplier_id": "V-UNKNOWN", "amount_abs": 500.0}])
        out = sp.score(new)
        assert out["supplier_anomaly_flag"].iloc[0] == False

    def test_profile_summary_runs(self):
        df = pd.DataFrame({
            "supplier_id": ["V-A"] * 15 + ["V-B"] * 15,
            "amount_abs":  np.random.lognormal(7, 1, 30),
        })
        sp = SupplierProfiler()
        sp.fit(df)
        summary = sp.profile_summary()
        assert "archetype" in summary.columns
        assert len(summary) == 2

    def test_zero_amount_skipped(self):
        df = pd.DataFrame({"supplier_id": ["V-A"] * 20, "amount_abs": [100.0] * 20})
        sp = SupplierProfiler()
        sp.fit(df)
        new = pd.DataFrame([{"supplier_id": "V-A", "amount_abs": 0.0}])
        out = sp.score(new)
        assert out["supplier_anomaly_flag"].iloc[0] == False


# ── Benford ───────────────────────────────────────────────────────────────────

class TestBenford:

    def test_first_digit_integers(self):
        assert first_digit(1234)     == 1
        assert first_digit(9_000_000) == 9
        assert first_digit(100)      == 1

    def test_first_digit_decimals(self):
        assert first_digit(0.0034)  == 3
        assert first_digit(0.00098) == 9

    def test_first_digit_zero_returns_none(self):
        assert first_digit(0) is None
        assert first_digit(-5) is None

    def test_benford_conforming_lognormal(self):
        """
        Lognormal data with wide sigma conforms to Benford.
        MAD should be below the non-conformity threshold.
        """
        np.random.seed(42)
        amounts = np.random.lognormal(mean=7, sigma=2.5, size=2000)
        result  = benford_test(amounts)
        assert result["sufficient_obs"] == True
        assert result["mad_score"] < 0.02   # generous — random variation

    def test_benford_manipulated_data_fails(self):
        """
        If digit 1 is suppressed (multiplied to start with 5),
        the MAD score should exceed the threshold.
        """
        np.random.seed(42)
        amounts = np.random.lognormal(mean=7, sigma=2.5, size=2000)
        manipulated = np.array([
            a * 5 if str(f"{a:.0f}")[0] == "1" else a
            for a in amounts
        ])
        result = benford_test(manipulated)
        assert result["sufficient_obs"] == True
        assert result["mad_score"] > 0.015

    def test_benford_small_sample_not_flagged(self):
        """Fewer than MIN_OBS (300) observations → sufficient_obs=False, not flagged."""
        result = benford_test(np.array([100.0, 200.0, 50.0]))
        assert result["sufficient_obs"] == False
        assert result["flagged"] == False

    def test_analyser_runs_on_df(self):
        np.random.seed(0)
        df = pd.DataFrame({
            "account_code": ["6200"] * 500,
            "amount_abs":   np.random.lognormal(7, 2, 500),
        })
        ba      = BenfordAnalyser()
        summary = ba.analyse(df)
        assert "account_code" in summary.columns
        assert "mad_score"    in summary.columns
        assert len(summary)   == 1

    def test_flag_lines_adds_column(self):
        np.random.seed(0)
        df = pd.DataFrame({
            "account_code": ["6200"] * 500,
            "amount_abs":   np.random.lognormal(7, 2, 500),
        })
        ba  = BenfordAnalyser()
        out = ba.flag_lines(df)
        assert "benford_gl_flagged" in out.columns
        assert out["benford_gl_flagged"].dtype == bool

    def test_flag_lines_multiple_accounts(self):
        np.random.seed(0)
        df = pd.DataFrame({
            "account_code": ["6200"] * 400 + ["6400"] * 400,
            "amount_abs":   np.random.lognormal(7, 2, 800),
        })
        ba  = BenfordAnalyser()
        out = ba.flag_lines(df)
        # Column should exist for all rows
        assert len(out) == 800
