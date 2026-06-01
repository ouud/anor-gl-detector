"""Generate deterministic synthetic, balanced GL data for local demos/tests.

Run:
    python scripts/generate_sample_data.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
out = Path("data/raw")
out.mkdir(parents=True, exist_ok=True)

suppliers = [
    ("V-001", "Office National Pty Ltd", "6200", "Office Expense"),
    ("V-002", "Acme Logistics Ltd", "6400", "Logistics Expense"),
    ("V-003", "Pinnacle Consulting", "6500", "Consulting Expense"),
    ("V-004", "Metro Security Pty Ltd", "7200", "Security Expense"),
]
ccs = ["CC-CORP", "CC-OPS", "CC-IT"]
users = ["U-AP01", "U-AP02", "U-FIN01", "U-MGR01"]

rows = []

def add_line(jid, line, date, account, account_name, cc, task, sid, sname, inv, inv_date,
             desc, amount, dc, je_type, prep, appr, source="ORACLE"):
    rows.append({
        "journal_id": jid,
        "journal_line_id": str(line),
        "posting_date": date.date().isoformat(),
        "posting_time": "10:00",
        "period": date.strftime("%Y-%m"),
        "account_code": account,
        "account_name": account_name,
        "cost_centre": cc,
        "task_code": task,
        "supplier_id": sid,
        "supplier_name": sname,
        "invoice_number": inv,
        "invoice_date": inv_date.date().isoformat(),
        "description": desc,
        "amount": amount,
        "debit_credit": dc,
        "je_type": je_type,
        "prepared_by": prep,
        "approved_by": appr,
        "source_system": source,
    })

for i in range(40):
    sid, sname, exp_acct, exp_name = suppliers[i % len(suppliers)]
    cc = ccs[i % len(ccs)]
    date = pd.Timestamp("2026-01-01") + pd.Timedelta(days=int(i % 110))
    amt = float(np.round(rng.lognormal(mean=8.0, sigma=0.55), 2))
    prep = users[i % 3]
    appr = "U-MGR01" if prep != "U-MGR01" else "U-FIN01"
    jid = f"JE-{1000+i}"
    inv = f"INV-{2000+i}"
    inv_date = date - pd.Timedelta(days=5)
    add_line(jid, 1, date, exp_acct, exp_name, cc, f"T-{100 + (i % 8)}", sid, sname, inv, inv_date,
             "Standard supplier invoice", amt, "DR", "AP", prep, appr)
    add_line(jid, 2, date, "2000", "Accounts Payable", cc, f"T-{100 + (i % 8)}", "", "", "", inv_date,
             "Standard supplier invoice", amt, "CR", "GL", prep, appr)

# Routine many-to-many payroll style journal; should be complex but known.
for j in range(2):
    date = pd.Timestamp("2026-02-28") + pd.DateOffset(months=j)
    jid = f"JE-PAY-{j+1}"
    prep = "U-FIN01"; appr = "U-MGR01"
    add_line(jid, 1, date, "5000", "Payroll Expense", "CC-CORP", "T-PAY", "", "", "", date,
             "Monthly payroll allocation", 6000.0, "DR", "PAYROLL", prep, appr)
    add_line(jid, 2, date, "5100", "Superannuation Expense", "CC-CORP", "T-PAY", "", "", "", date,
             "Monthly payroll allocation", 4000.0, "DR", "PAYROLL", prep, appr)
    add_line(jid, 3, date, "2200", "Payroll Clearing", "CC-CORP", "T-PAY", "", "", "", date,
             "Monthly payroll allocation", 8500.0, "CR", "PAYROLL", prep, appr)
    add_line(jid, 4, date, "2300", "Tax Payable", "CC-CORP", "T-PAY", "", "", "", date,
             "Monthly payroll allocation", 1500.0, "CR", "PAYROLL", prep, appr)

# Review cases.
# exact duplicate pair: duplicate full journals
for suffix in ["1", "2"]:
    date = pd.Timestamp("2026-04-15")
    jid = f"JE-DUP-{suffix}"
    add_line(jid, 1, date, "6200", "Office Expense", "CC-CORP", "T-100", "V-001", "Office National Pty Ltd", "INV-DUP-001", date,
             "Standard supplier invoice", 3524.85, "DR", "AP", "U-AP01", "U-MGR01")
    add_line(jid, 2, date, "2000", "Accounts Payable", "CC-CORP", "T-100", "", "", "", date,
             "Standard supplier invoice", 3524.85, "CR", "GL", "U-AP01", "U-MGR01")

# after-hours manual threshold case, balanced
for line, acct, name, dc, amt in [(1, "6500", "Consulting Expense", "DR", 49999.0), (2, "2000", "Accounts Payable", "CR", 49999.0)]:
    rows.append({**rows[0], "journal_id": "JE-RISK-1", "journal_line_id": str(line), "posting_date": "2026-04-30", "posting_time": "23:45", "account_code": acct, "account_name": name, "description": "MANUAL ADJUSTMENT", "amount": amt, "debit_credit": dc, "prepared_by": "U-FIN01", "approved_by": "U-FIN01", "invoice_number": "INV-RISK-1"})

# unbalanced journal
add_line("JE-UNBAL-1", 1, pd.Timestamp("2026-04-10"), "6400", "Logistics Expense", "CC-OPS", "T-101", "V-002", "Acme Logistics Ltd", "INV-UNBAL", pd.Timestamp("2026-04-05"), "Bad unbalanced journal", 1000.0, "DR", "MANUAL", "U-FIN01", "U-MGR01")
add_line("JE-UNBAL-1", 2, pd.Timestamp("2026-04-10"), "2000", "Accounts Payable", "CC-OPS", "T-101", "", "", "", pd.Timestamp("2026-04-05"), "Bad unbalanced journal", 900.0, "CR", "MANUAL", "U-FIN01", "U-MGR01")

# high-risk suspense pair
add_line("JE-SUSP-1", 1, pd.Timestamp("2026-04-11"), "9999", "Suspense Account", "CC-CORP", "", "", "", "", pd.Timestamp("2026-04-11"), "Suspense clearing", 5000.0, "DR", "MANUAL", "U-FIN01", "U-MGR01")
add_line("JE-SUSP-1", 2, pd.Timestamp("2026-04-11"), "1000", "Cash at Bank", "CC-CORP", "", "", "", "", pd.Timestamp("2026-04-11"), "Suspense clearing", 5000.0, "CR", "MANUAL", "U-FIN01", "U-MGR01")

# normal-balance-positive example with no debit_credit, still balanced by account type/sign.
add_line("JE-NB-1", 1, pd.Timestamp("2026-04-12"), "6200", "Office Expense", "CC-CORP", "T-100", "V-001", "Office National Pty Ltd", "INV-NB-1", pd.Timestamp("2026-04-07"), "No DC field normal balance sign", 1000.0, "", "AP", "U-AP01", "U-MGR01")
add_line("JE-NB-1", 2, pd.Timestamp("2026-04-12"), "2000", "Accounts Payable", "CC-CORP", "T-100", "", "", "", pd.Timestamp("2026-04-07"), "No DC field normal balance sign", 1000.0, "", "GL", "U-AP01", "U-MGR01")

df = pd.DataFrame(rows)
# Keep AP invoice duplicate logic on supplier/expense lines; GL offset lines usually do not carry supplier invoice metadata.
offset_mask = df["account_code"].isin(["2000", "2100", "2200", "2300", "1000"]) & df["debit_credit"].eq("CR")
df.loc[offset_mask, ["supplier_id", "supplier_name", "invoice_number"]] = ""
df.loc[offset_mask & df["je_type"].eq("AP"), "je_type"] = "GL"
df.to_csv(out / "gl_sample.csv", index=False)
print(f"Wrote {len(df)} rows to {out / 'gl_sample.csv'}")
