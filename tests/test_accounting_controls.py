import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))

import pandas as pd

from src.accounting.accounting_engine import (
    standardize_accounting,
    add_accounting_controls_and_pairs,
)


def _df(rows):
    base = []
    for r in rows:
        x = {
            "journal_id": r.get("journal_id", "JE-1"),
            "journal_line_id": r.get("journal_line_id", "1"),
            "account_code": r["account_code"],
            "amount": r["amount"],
            "amount_abs": abs(r["amount"]),
            "debit_credit": r.get("debit_credit", ""),
            "posting_date": pd.Timestamp("2026-04-01"),
            "account_name": "",
            "description": "test",
            "cost_centre": "CC",
            "supplier_id": "",
            "supplier_name": "",
            "invoice_number": "",
            "prepared_by": "u1",
            "approved_by": "u2",
            "je_type": "MANUAL",
            "source_system": "TEST",
            "task_code": "",
        }
        base.append(x)
    return pd.DataFrame(base)


def test_normal_balance_positive_infers_liability_credit_from_positive_amount():
    df = _df([
        {"account_code": "6200", "amount": 1000.0},
        {"account_code": "2000", "amount": 1000.0},
    ])
    out = standardize_accounting(df, "config/chart_of_accounts_sample.csv", "normal_balance_positive")
    assert out.loc[0, "posting_direction"] == "debit"
    assert out.loc[1, "posting_direction"] == "credit"


def test_batch_balance_flags_unbalanced_journal():
    df = _df([
        {"account_code": "6400", "amount": 1000.0, "debit_credit": "DR"},
        {"account_code": "2000", "amount": 900.0, "debit_credit": "CR"},
    ])
    std = standardize_accounting(df, "config/chart_of_accounts_sample.csv", "normal_balance_positive")
    out, _ = add_accounting_controls_and_pairs(std, balance_tolerance=0.01, pair_dictionary_path="config/journal_pair_categories_sample.csv")
    assert out["rule_batch_unbalanced"].all()
    assert out["batch_balance_diff"].iloc[0] == 100.0


def test_many_to_many_known_payroll_pattern_is_complex_but_known():
    df = _df([
        {"journal_id": "JE-PAY", "account_code": "5000", "amount": 6000.0, "debit_credit": "DR"},
        {"journal_id": "JE-PAY", "account_code": "5100", "amount": 4000.0, "debit_credit": "DR"},
        {"journal_id": "JE-PAY", "account_code": "2200", "amount": 8500.0, "debit_credit": "CR"},
        {"journal_id": "JE-PAY", "account_code": "2300", "amount": 1500.0, "debit_credit": "CR"},
    ])
    std = standardize_accounting(df, "config/chart_of_accounts_sample.csv", "normal_balance_positive")
    out, _ = add_accounting_controls_and_pairs(std, balance_tolerance=0.01, pair_dictionary_path="config/journal_pair_categories_sample.csv")
    assert (out["journal_structure_type"] == "many_to_many").all()
    assert out["rule_complex_journal_structure"].all()
    assert (out["known_business_category"] == "payroll_journal").all()
    assert not out["rule_high_risk_journal_pair"].any()


def test_accounting_controls_handle_empty_score_frame():
    df = _df([
        {"account_code": "6200", "amount": 1000.0},
    ]).iloc[0:0]
    std = standardize_accounting(df, "config/chart_of_accounts_sample.csv", "normal_balance_positive")
    out, _ = add_accounting_controls_and_pairs(
        std,
        balance_tolerance=0.01,
        pair_dictionary_path="config/journal_pair_categories_sample.csv",
    )
    assert out.empty
    assert "batch_balance_diff" in out.columns
    assert "rule_batch_unbalanced" in out.columns
