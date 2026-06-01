"""
tests/test_dedupe_invoice.py
Run: pytest tests/test_dedupe_invoice.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

import pandas as pd
import pytest
from src.dedupe.dedupe_engine import (
    detect_invoice_number_reuse,
    detect_missing_invoice,
    apply_dedupe_checks,
)


def _make_row(supplier="ACME", inv="INV-001", amount=1000.0,
              je_type="AP", description="Payment", reason_code=""):
    return {
        "normalized_supplier_name": supplier,
        "supplier_id":   "V-001",
        "account_code":  "6400",
        "cost_centre":   "CC-OPS",
        "posting_date":  pd.Timestamp("2026-04-15"),
        "invoice_number": inv,
        "amount":         amount,
        "amount_abs":     abs(amount),
        "je_type":        je_type,
        "description":    description,
        "reason_code":    reason_code,
    }


# ── Invoice reuse ─────────────────────────────────────────────────────────────

class TestInvoiceReuse:

    def test_same_invoice_twice_is_high_risk(self):
        """Two positive entries with same supplier + invoice → HIGH."""
        df = pd.DataFrame([
            _make_row(inv="INV-001", amount=1000.0),
            _make_row(inv="INV-001", amount=1000.0),
        ])
        out = detect_invoice_number_reuse(df)
        assert out["dup_invoice_reuse"].all()
        assert (out["dup_invoice_reuse_risk"] == "high").all()

    def test_different_invoices_not_flagged(self):
        """Different invoice numbers → no flag."""
        df = pd.DataFrame([
            _make_row(inv="INV-001", amount=1000.0),
            _make_row(inv="INV-002", amount=1000.0),
        ])
        out = detect_invoice_number_reuse(df)
        assert not out["dup_invoice_reuse"].any()

    def test_credit_note_pair_is_medium_risk(self):
        """Positive + matching negative (credit note) → MEDIUM, not HIGH."""
        df = pd.DataFrame([
            _make_row(inv="INV-001", amount=1000.0),
            _make_row(inv="INV-001", amount=-1000.0),
        ])
        out = detect_invoice_number_reuse(df)
        assert out["dup_invoice_reuse"].all()
        assert (out["dup_invoice_reuse_risk"] == "medium").all()

    def test_instalment_keyword_is_medium_risk(self):
        """Same invoice but description contains PARTIAL → MEDIUM."""
        df = pd.DataFrame([
            _make_row(inv="INV-001", amount=500.0,
                      description="Partial payment 1 of 2"),
            _make_row(inv="INV-001", amount=500.0,
                      description="Partial payment 2 of 2"),
        ])
        out = detect_invoice_number_reuse(df)
        assert out["dup_invoice_reuse"].all()
        assert (out["dup_invoice_reuse_risk"] == "medium").all()

    def test_progress_claim_is_medium_risk(self):
        """Construction progress claims often reuse base invoice → MEDIUM."""
        df = pd.DataFrame([
            _make_row(inv="INV-042", amount=25000.0,
                      description="Progress claim month 1"),
            _make_row(inv="INV-042", amount=25000.0,
                      description="Progress claim month 2"),
        ])
        out = detect_invoice_number_reuse(df)
        assert (out["dup_invoice_reuse_risk"] == "medium").all()

    def test_reason_code_present_is_low_risk(self):
        """reason_code populated → LOW (someone documented it)."""
        df = pd.DataFrame([
            _make_row(inv="INV-001", amount=1000.0, reason_code="APPROVED-CFO"),
            _make_row(inv="INV-001", amount=1000.0, reason_code="APPROVED-CFO"),
        ])
        out = detect_invoice_number_reuse(df)
        assert out["dup_invoice_reuse"].all()
        assert (out["dup_invoice_reuse_risk"] == "low").all()

    def test_blank_invoice_number_skipped(self):
        """Blank invoice numbers are handled by strategy 7, not here."""
        df = pd.DataFrame([
            _make_row(inv="", amount=1000.0),
            _make_row(inv="", amount=1000.0),
        ])
        out = detect_invoice_number_reuse(df)
        # Blank invoices should NOT be flagged by this strategy
        assert not out["dup_invoice_reuse"].any()

    def test_different_suppliers_same_invoice_not_flagged(self):
        """Same invoice number, different suppliers → not a duplicate."""
        df = pd.DataFrame([
            _make_row(supplier="ACME",    inv="INV-001", amount=1000.0),
            _make_row(supplier="PINNACLE", inv="INV-001", amount=1000.0),
        ])
        out = detect_invoice_number_reuse(df)
        assert not out["dup_invoice_reuse"].any()

    def test_three_entries_same_invoice_all_flagged(self):
        """Three entries with same invoice → all three flagged."""
        df = pd.DataFrame([
            _make_row(inv="INV-001", amount=1000.0),
            _make_row(inv="INV-001", amount=1000.0),
            _make_row(inv="INV-001", amount=1000.0),
        ])
        out = detect_invoice_number_reuse(df)
        assert out["dup_invoice_reuse"].all()
        assert (out["dup_invoice_reuse_risk"] == "high").all()


# ── Missing invoice ───────────────────────────────────────────────────────────

class TestMissingInvoice:

    def test_ap_with_blank_invoice_flagged(self):
        """AP entry + blank invoice_number → flag."""
        df = pd.DataFrame([_make_row(inv="", je_type="AP")])
        out = detect_missing_invoice(df)
        assert out["dup_missing_invoice"].iloc[0] == True

    def test_ap_with_invoice_not_flagged(self):
        """AP entry with a proper invoice number → no flag."""
        df = pd.DataFrame([_make_row(inv="INV-001", je_type="AP")])
        out = detect_missing_invoice(df)
        assert out["dup_missing_invoice"].iloc[0] == False

    def test_manual_je_blank_invoice_not_flagged(self):
        """MANUAL entries don't need an invoice number."""
        df = pd.DataFrame([_make_row(inv="", je_type="MANUAL")])
        out = detect_missing_invoice(df)
        assert out["dup_missing_invoice"].iloc[0] == False

    def test_accrual_blank_invoice_not_flagged(self):
        """ACCRUAL entries are estimates — invoice not yet received."""
        df = pd.DataFrame([_make_row(inv="", je_type="ACCRUAL")])
        out = detect_missing_invoice(df)
        assert out["dup_missing_invoice"].iloc[0] == False

    def test_reversal_blank_invoice_not_flagged(self):
        """REVERSAL entries reference a prior entry, not a new invoice."""
        df = pd.DataFrame([_make_row(inv="", je_type="REVERSAL")])
        out = detect_missing_invoice(df)
        assert out["dup_missing_invoice"].iloc[0] == False

    def test_null_invoice_treated_as_blank(self):
        """None/NaN invoice_number on AP → flag."""
        df = pd.DataFrame([_make_row(inv=None, je_type="AP")])
        df["invoice_number"] = None
        out = detect_missing_invoice(df)
        assert out["dup_missing_invoice"].iloc[0] == True


# ── Integration: apply_dedupe_checks ─────────────────────────────────────────

class TestIntegration:

    def test_invoice_reuse_in_full_pipeline(self):
        """Invoice reuse HIGH is captured by apply_dedupe_checks."""
        df = pd.DataFrame([
            _make_row(inv="INV-999", amount=5000.0),
            _make_row(inv="INV-999", amount=5000.0),
            _make_row(inv="INV-001", amount=1500.0),   # clean line
        ])
        out = apply_dedupe_checks(df)
        assert out.loc[0, "duplicate_flag"] == True
        assert out.loc[1, "duplicate_flag"] == True
        assert out.loc[2, "duplicate_flag"] == False
        # High risk reuse shows in reason
        assert "INVOICE REUSE" in out.loc[0, "duplicate_reason"]
        assert out.loc[0, "duplicate_risk_level"] == "high"

    def test_missing_invoice_in_full_pipeline(self):
        """Missing invoice on AP captured by apply_dedupe_checks."""
        df = pd.DataFrame([
            _make_row(inv="",      je_type="AP",  amount=999.0),   # missing invoice
            _make_row(inv="INV-1", je_type="AP",  amount=1234.0),  # clean, different amount
        ])
        out = apply_dedupe_checks(df)
        assert out.loc[0, "duplicate_flag"] == True
        assert "invoice reference" in out.loc[0, "duplicate_reason"].lower()
        assert out.loc[1, "duplicate_flag"] == False

    def test_risk_level_populated(self):
        """duplicate_risk_level is always populated when flagged."""
        df = pd.DataFrame([
            _make_row(inv="INV-001", amount=1000.0),
            _make_row(inv="INV-001", amount=1000.0),
        ])
        out = apply_dedupe_checks(df)
        flagged = out[out["duplicate_flag"]]
        assert (flagged["duplicate_risk_level"] != "").all()
