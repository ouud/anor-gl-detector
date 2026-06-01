import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

import pandas as pd

from src.dedupe.dedupe_engine import (
    detect_exact_duplicates,
    detect_fuzzy_invoice_duplicates,
    detect_near_duplicates,
    detect_supplier_alias_duplicates,
    detect_invoice_number_reuse,
)
from src.cleaning.clean_gl import clean_gl_data


def _base_rows():
    return pd.DataFrame({
        "entry_id": [1, 2],
        "normalized_supplier_name": ["ACME", "ACME"],
        "supplier_id": ["V-1", "V-1"],
        "account_code": ["6400", "6400"],
        "cost_centre": ["CC-OPS", "CC-OPS"],
        "posting_date": pd.to_datetime(["2026-04-10", "2026-04-10"]),
        "invoice_number": ["INV-001", "INV-001"],
        "amount": [1000.0, 1000.0],
        "amount_abs": [1000.0, 1000.0],
        "je_type": ["AP", "AP"],
        "description": ["Payment", "Payment"],
    })


def test_exact_duplicate_does_not_match_signed_reversal_pair():
    df = _base_rows()
    df["amount"] = [1000.0, -1000.0]
    df["amount_abs"] = [1000.0, 1000.0]
    out = detect_exact_duplicates(df)
    assert not out["dup_exact"].any()


def test_near_duplicate_marks_both_sides_and_match_ids():
    df = _base_rows()
    df["posting_date"] = pd.to_datetime(["2026-04-10", "2026-04-12"])
    df["amount"] = [1000.0, 1005.0]
    df["amount_abs"] = [1000.0, 1005.0]
    df["invoice_number"] = ["INV-A", "INV-B"]
    out = detect_near_duplicates(df)
    assert out["dup_near"].all()
    assert out.loc[0, "duplicate_match_entry_ids"] == "2"
    assert out.loc[1, "duplicate_match_entry_ids"] == "1"


def test_supplier_alias_preserves_original_index_after_merge():
    df = _base_rows()
    df.index = [10, 20]
    df["entry_id"] = [101, 202]
    df["supplier_id"] = ["V-900", "V-901"]
    df["invoice_number"] = ["ALIAS-777", "ALIAS777"]
    out = detect_supplier_alias_duplicates(df)
    assert out.loc[10, "dup_supplier_alias"] == True
    assert out.loc[20, "dup_supplier_alias"] == True


def test_fuzzy_invoice_marks_both_sides_and_match_ids():
    df = _base_rows()
    df["invoice_number"] = ["INV-1001", "INV-100I"]
    df["amount"] = [1000.0, 1005.0]
    df["amount_abs"] = [1000.0, 1005.0]
    out = detect_fuzzy_invoice_duplicates(df)
    assert out["dup_fuzzy_invoice"].all()
    assert out.loc[0, "duplicate_match_entry_ids"] == "2"
    assert out.loc[1, "duplicate_match_entry_ids"] == "1"
    assert out["duplicate_strategy"].eq("fuzzy_invoice").all()


def test_invoice_reuse_uses_normalized_invoice_number():
    df = _base_rows()
    df["invoice_number"] = ["INV-001", "INV001"]
    out = detect_invoice_number_reuse(df)
    assert out["dup_invoice_reuse"].all()
    assert (out["dup_invoice_reuse_risk"] == "high").all()


def test_clean_gl_adds_invoice_number_norm():
    raw = pd.DataFrame({
        "Posting Date": ["15/04/2026"],
        "Amount": ["$1,000"],
        "Supplier Name": ["Acme Pty Ltd"],
        "Invoice #": ["INV-001"],
    })
    out = clean_gl_data(raw)
    assert out.loc[0, "invoice_number_norm"] == "INV001"
