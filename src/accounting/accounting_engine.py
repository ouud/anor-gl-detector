"""
accounting_engine.py
--------------------
Accounting-aware GL standardisation and journal structure intelligence.

This module makes the anomaly detector work with common GL exports that either:
  1. provide explicit debit/credit direction, or
  2. provide only GL code + signed amount, where the sign must be interpreted
     using the account's normal balance.

It adds:
  - account_type / normal_balance mapping from a chart of accounts file
  - posting_direction standardisation
  - standard debit / credit amounts
  - batch balance and accounting-equation checks
  - journal complexity classification
  - debit-credit GL pair frequency and business category mapping
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

DEBIT_NORMAL_TYPES = {"ASSET", "EXPENSE", "CONTRA_LIABILITY", "CONTRA_EQUITY", "CONTRA_REVENUE"}
CREDIT_NORMAL_TYPES = {"LIABILITY", "EQUITY", "OWNER_EQUITY", "OWNERS_EQUITY", "REVENUE", "INCOME", "CONTRA_ASSET", "CONTRA_EXPENSE"}
HIGH_RISK_ACCOUNT_TYPES = {"SUSPENSE"}
SUPPORTED_SIGN_CONVENTIONS = {"debit_positive", "credit_positive", "normal_balance_positive"}


def _clean_code(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


def normal_balance_from_account_type(account_type: str) -> str:
    at = _clean_code(account_type)
    if at in DEBIT_NORMAL_TYPES:
        return "debit"
    if at in CREDIT_NORMAL_TYPES:
        return "credit"
    return "unknown"


def load_chart_of_accounts(path: str | None) -> pd.DataFrame:
    """Load COA mapping with columns: account_code, account_type, normal_balance."""
    if not path:
        return pd.DataFrame(columns=["account_code", "account_name_map", "account_type", "normal_balance"])
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["account_code", "account_name_map", "account_type", "normal_balance"])
    if p.suffix.lower() in {".xlsx", ".xls"}:
        coa = pd.read_excel(p)
    else:
        coa = pd.read_csv(p)
    coa = coa.copy()
    coa.columns = [str(c).strip().lower().replace(" ", "_") for c in coa.columns]
    if "gl_code" in coa.columns and "account_code" not in coa.columns:
        coa = coa.rename(columns={"gl_code": "account_code"})
    if "account" in coa.columns and "account_code" not in coa.columns:
        coa = coa.rename(columns={"account": "account_code"})
    if "normal_bal" in coa.columns and "normal_balance" not in coa.columns:
        coa = coa.rename(columns={"normal_bal": "normal_balance"})
    for col in ["account_code", "account_type", "normal_balance"]:
        if col not in coa.columns:
            coa[col] = ""
    if "account_name" in coa.columns:
        coa = coa.rename(columns={"account_name": "account_name_map"})
    else:
        coa["account_name_map"] = ""
    coa["account_code"] = coa["account_code"].apply(_clean_code)
    coa["account_type"] = coa["account_type"].apply(_clean_code).str.lower()
    coa["normal_balance"] = coa["normal_balance"].apply(_clean_code).str.lower()
    missing_nb = coa["normal_balance"].isin(["", "unknown"])
    coa.loc[missing_nb, "normal_balance"] = coa.loc[missing_nb, "account_type"].apply(normal_balance_from_account_type)
    return coa[["account_code", "account_name_map", "account_type", "normal_balance"]].drop_duplicates("account_code")


def attach_account_mapping(df: pd.DataFrame, account_mapping_path: str | None = None) -> pd.DataFrame:
    """Attach account_type and normal_balance from COA; keep source values if provided."""
    out = df.copy()
    for col in ["account_type", "normal_balance", "account_name"]:
        if col not in out.columns:
            out[col] = ""
    out["account_code"] = out["account_code"].apply(_clean_code)
    out["_source_account_type"] = out["account_type"].fillna("").astype(str)
    out["_source_normal_balance"] = out["normal_balance"].fillna("").astype(str)
    out["_source_account_name"] = out["account_name"].fillna("").astype(str)

    coa = load_chart_of_accounts(account_mapping_path)
    if not coa.empty:
        out = out.merge(coa, how="left", on="account_code")
    else:
        out["account_type_y"] = ""
        out["normal_balance_y"] = ""
        out["account_name_map"] = ""

    # Prefer values provided by the GL export. Fill blanks from COA mapping.
    coa_type = out["account_type_y"].fillna("") if "account_type_y" in out.columns else out.get("account_type", "")
    coa_nb = out["normal_balance_y"].fillna("") if "normal_balance_y" in out.columns else out.get("normal_balance", "")
    coa_name = out["account_name_map"].fillna("") if "account_name_map" in out.columns else ""

    out["account_type"] = np.where(out["_source_account_type"].str.strip().ne(""), out["_source_account_type"], coa_type)
    out["normal_balance"] = np.where(out["_source_normal_balance"].str.strip().ne(""), out["_source_normal_balance"], coa_nb)
    out["account_name"] = np.where(out["_source_account_name"].str.strip().ne(""), out["_source_account_name"], coa_name)

    drop_cols = [
        c for c in out.columns
        if c.endswith("_x") or c.endswith("_y") or c in {"account_name_map", "_source_account_type", "_source_normal_balance", "_source_account_name"}
    ]
    out = out.drop(columns=drop_cols, errors="ignore")

    out["account_type"] = out["account_type"].apply(_clean_code).str.lower()
    out["normal_balance"] = out["normal_balance"].apply(_clean_code).str.lower()
    missing_nb = out["normal_balance"].isin(["", "unknown"])
    out.loc[missing_nb, "normal_balance"] = out.loc[missing_nb, "account_type"].apply(normal_balance_from_account_type)
    out["account_mapping_missing"] = out["account_type"].eq("") | out["normal_balance"].isin(["", "unknown"])
    return out

def infer_posting_direction(row: pd.Series, sign_convention: str = "debit_positive") -> str:
    """Infer debit/credit/unknown for a journal line."""
    dc = _clean_code(row.get("debit_credit", ""))
    if dc in {"D", "DR", "DEBIT"}:
        return "debit"
    if dc in {"C", "CR", "CREDIT"}:
        return "credit"

    amount = row.get("amount", 0.0)
    try:
        amount = float(amount)
    except Exception:
        amount = 0.0
    if abs(amount) == 0:
        return "unknown"

    sign_convention = sign_convention if sign_convention in SUPPORTED_SIGN_CONVENTIONS else "debit_positive"
    if sign_convention == "debit_positive":
        return "debit" if amount > 0 else "credit"
    if sign_convention == "credit_positive":
        return "credit" if amount > 0 else "debit"

    # normal_balance_positive: positive means movement in the normal balance direction.
    nb = str(row.get("normal_balance", "")).strip().lower()
    if nb == "debit":
        return "debit" if amount > 0 else "credit"
    if nb == "credit":
        return "credit" if amount > 0 else "debit"
    return "unknown"


def standardize_accounting(
    df: pd.DataFrame,
    account_mapping_path: str | None = None,
    amount_sign_convention: str = "debit_positive",
) -> pd.DataFrame:
    """Add accounting-aware line-level fields used by controls and features."""
    out = attach_account_mapping(df, account_mapping_path)
    out["posting_direction"] = out.apply(
        lambda r: infer_posting_direction(r, amount_sign_convention), axis=1
    )
    out["standard_debit_amount"] = np.where(
        out["posting_direction"].eq("debit"), out["amount_abs"], 0.0
    ).astype(float)
    out["standard_credit_amount"] = np.where(
        out["posting_direction"].eq("credit"), out["amount_abs"], 0.0
    ).astype(float)
    out["signed_amount_standard"] = out["standard_debit_amount"] - out["standard_credit_amount"]
    known_nb = out["normal_balance"].isin(["debit", "credit"])
    known_dir = out["posting_direction"].isin(["debit", "credit"])
    out["account_movement"] = np.where(
        known_nb & known_dir & out["posting_direction"].eq(out["normal_balance"]),
        out["amount_abs"],
        np.where(known_nb & known_dir, -out["amount_abs"], 0.0),
    ).astype(float)
    out["rule_unknown_posting_direction"] = out["posting_direction"].eq("unknown")
    out["rule_incomplete_account_mapping"] = out["account_mapping_missing"].astype(bool)
    out["rule_unusual_account_direction"] = (
        out["posting_direction"].isin(["debit", "credit"])
        & out["normal_balance"].isin(["debit", "credit"])
        & out["posting_direction"].ne(out["normal_balance"])
    )
    return out


def _structure_type(debit_gl_count: int, credit_gl_count: int) -> str:
    if debit_gl_count <= 0 or credit_gl_count <= 0:
        return "unknown"
    if debit_gl_count == 1 and credit_gl_count == 1:
        return "one_to_one"
    if debit_gl_count == 1 and credit_gl_count > 1:
        return "one_to_many"
    if debit_gl_count > 1 and credit_gl_count == 1:
        return "many_to_one"
    return "many_to_many"


def add_batch_controls(df: pd.DataFrame, balance_tolerance: float = 0.01) -> pd.DataFrame:
    """Broadcast batch-level balance, equation and complexity checks to lines."""
    out = df.copy()
    if "journal_id" not in out.columns:
        out["journal_id"] = ""
    batch_defaults = {
        "batch_debit_total": 0.0,
        "batch_credit_total": 0.0,
        "batch_balance_diff": 0.0,
        "batch_line_count": 0,
        "debit_line_count": 0,
        "credit_line_count": 0,
        "debit_gl_count": 0,
        "credit_gl_count": 0,
        "journal_pair_count": 0,
        "journal_structure_type": "unknown",
        "batch_equation_left": 0.0,
        "batch_equation_right": 0.0,
        "batch_equation_diff": 0.0,
        "batch_unknown_direction_count": 0,
        "batch_mapping_missing_count": 0,
        "batch_is_balanced": False,
        "rule_batch_unbalanced": False,
        "rule_accounting_equation_unbalanced": False,
        "rule_complex_journal_structure": False,
    }
    if out.empty:
        for col, value in batch_defaults.items():
            out[col] = pd.Series(dtype=type(value))
        return out
    records = []
    for jid, g in out.groupby("journal_id", dropna=False):
        debit_total = float(g["standard_debit_amount"].sum()) if "standard_debit_amount" in g else 0.0
        credit_total = float(g["standard_credit_amount"].sum()) if "standard_credit_amount" in g else 0.0
        diff = debit_total - credit_total
        dgl = set(g.loc[g["posting_direction"].eq("debit"), "account_code"].astype(str))
        cgl = set(g.loc[g["posting_direction"].eq("credit"), "account_code"].astype(str))
        dline = int(g["posting_direction"].eq("debit").sum())
        cline = int(g["posting_direction"].eq("credit").sum())
        stype = _structure_type(len(dgl), len(cgl))
        # Accounting equation movement check.
        nb = g["normal_balance"].fillna("").astype(str).str.lower()
        # Use normal balance rather than only account_type so clearing/tax accounts can still be validated.
        left = float(g.loc[nb.eq("debit"), "account_movement"].sum())
        right = float(g.loc[nb.eq("credit"), "account_movement"].sum())
        eqdiff = left - right
        unknown_direction_count = int(g["posting_direction"].eq("unknown").sum())
        mapping_missing_count = int(g.get("account_mapping_missing", pd.Series(False, index=g.index)).astype(bool).sum())
        pair_count = int(len(dgl) * len(cgl)) if dgl and cgl else 0
        complex_flag = bool(stype == "many_to_many" or pair_count >= 4 or len(g) >= 6)
        records.append({
            "journal_id": jid,
            "batch_debit_total": debit_total,
            "batch_credit_total": credit_total,
            "batch_balance_diff": diff,
            "batch_line_count": int(len(g)),
            "debit_line_count": dline,
            "credit_line_count": cline,
            "debit_gl_count": int(len(dgl)),
            "credit_gl_count": int(len(cgl)),
            "journal_pair_count": pair_count,
            "journal_structure_type": stype,
            "batch_equation_left": left,
            "batch_equation_right": right,
            "batch_equation_diff": eqdiff,
            "batch_unknown_direction_count": unknown_direction_count,
            "batch_mapping_missing_count": mapping_missing_count,
            "batch_is_balanced": bool(abs(diff) <= balance_tolerance and unknown_direction_count == 0),
            "rule_batch_unbalanced": bool(abs(diff) > balance_tolerance and unknown_direction_count == 0),
            "rule_accounting_equation_unbalanced": bool(abs(eqdiff) > balance_tolerance and mapping_missing_count == 0),
            "rule_complex_journal_structure": complex_flag,
        })
    batch = pd.DataFrame(records, columns=["journal_id", *batch_defaults.keys()])
    out = out.merge(batch, on="journal_id", how="left")
    return out


def _signature(debits: Iterable[str], credits: Iterable[str]) -> str:
    d = ",".join(sorted(set([_clean_code(x) for x in debits if _clean_code(x)])))
    c = ",".join(sorted(set([_clean_code(x) for x in credits if _clean_code(x)])))
    return f"DR:{d}|CR:{c}" if d or c else ""


def _journal_pairs(g: pd.DataFrame) -> list[dict]:
    deb = g.loc[g["posting_direction"].eq("debit"), ["account_code", "account_type"]].drop_duplicates()
    cre = g.loc[g["posting_direction"].eq("credit"), ["account_code", "account_type"]].drop_duplicates()
    pairs = []
    for _, d in deb.iterrows():
        for _, c in cre.iterrows():
            dcode, ccode = _clean_code(d["account_code"]), _clean_code(c["account_code"])
            if not dcode or not ccode:
                continue
            pairs.append({
                "pair_key": f"{dcode}->{ccode}",
                "debit_account_code": dcode,
                "credit_account_code": ccode,
                "debit_account_type": str(d.get("account_type", "")).lower(),
                "credit_account_type": str(c.get("account_type", "")).lower(),
                "type_pair_key": f"{str(d.get('account_type','')).lower()}->{str(c.get('account_type','')).lower()}",
            })
    return pairs


def load_pair_dictionary(path: str | None) -> tuple[dict, dict]:
    """Return exact signature dict and account-type pair dict."""
    exact, type_pairs = {}, {}
    if not path:
        return exact, type_pairs
    p = Path(path)
    if not p.exists():
        return exact, type_pairs
    df = pd.read_csv(p) if p.suffix.lower() != ".xlsx" else pd.read_excel(p)
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    for _, r in df.iterrows():
        rec = {
            "business_category": str(r.get("business_category", "")).strip(),
            "risk_level": str(r.get("risk_level", "medium")).strip().lower(),
            "explanation": str(r.get("explanation", "")).strip(),
        }
        pk = str(r.get("pattern_key", "")).strip().upper()
        if pk:
            exact[pk] = rec
        da = str(r.get("debit_account_type", "")).strip().lower()
        ca = str(r.get("credit_account_type", "")).strip().lower()
        if da and ca:
            type_pairs[f"{da}->{ca}"] = rec
    return exact, type_pairs


@dataclass
class JournalPairProfiler:
    """Learns common debit-credit GL pairs from a baseline population."""

    dictionary_path: str | None = None
    rare_threshold: float = 0.98

    def __post_init__(self):
        self.pair_counts_: dict[str, int] = {}
        self.total_pairs_: int = 0
        self.exact_dict_, self.type_dict_ = load_pair_dictionary(self.dictionary_path)

    def fit(self, df: pd.DataFrame) -> "JournalPairProfiler":
        counts = {}
        total = 0
        for _, g in df.groupby("journal_id", dropna=False):
            for p in _journal_pairs(g):
                counts[p["pair_key"]] = counts.get(p["pair_key"], 0) + 1
                total += 1
        self.pair_counts_ = counts
        self.total_pairs_ = total
        return self

    def _lookup_category(self, signature: str, pairs: list[dict]) -> tuple[str, str, str, int]:
        if signature and signature.upper() in self.exact_dict_:
            rec = self.exact_dict_[signature.upper()]
            return rec["business_category"], rec["risk_level"], rec["explanation"], int(rec["risk_level"] == "high")
        cats, risks, explanations, high_count = [], [], [], 0
        for p in pairs:
            rec = self.type_dict_.get(p["type_pair_key"])
            if rec:
                cats.append(rec["business_category"])
                risks.append(rec["risk_level"])
                explanations.append(rec["explanation"])
                high_count += int(rec["risk_level"] == "high")
            if p["debit_account_type"] in HIGH_RISK_ACCOUNT_TYPES or p["credit_account_type"] in HIGH_RISK_ACCOUNT_TYPES:
                cats.append("suspense_or_exception_movement")
                risks.append("high")
                explanations.append("Suspense account involved in debit-credit pair.")
                high_count += 1
        category = "; ".join(sorted(set([c for c in cats if c])))
        risk = "high" if "high" in risks else "medium" if "medium" in risks else ""
        explanation = "; ".join(sorted(set([e for e in explanations if e])))
        return category, risk, explanation, high_count

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        pair_defaults = {
            "journal_pair_signature": "",
            "journal_pair_rarity_max": 0.0,
            "journal_pair_rarity_mean": 0.0,
            "journal_pair_unknown_count": 0,
            "journal_pair_high_risk_count": 0,
            "known_business_category": "",
            "known_pair_risk_level": "",
            "known_pair_explanation": "",
            "rule_rare_journal_pair": False,
            "rule_unknown_journal_pair": False,
            "rule_high_risk_journal_pair": False,
        }
        if out.empty:
            for col, value in pair_defaults.items():
                out[col] = pd.Series(dtype=type(value))
            return out
        recs = []
        denom = max(self.total_pairs_, 1)
        for jid, g in out.groupby("journal_id", dropna=False):
            pairs = _journal_pairs(g)
            debits = [p["debit_account_code"] for p in pairs]
            credits = [p["credit_account_code"] for p in pairs]
            sig = _signature(debits, credits)
            if pairs:
                rarities = []
                unknown = 0
                for p in pairs:
                    freq = self.pair_counts_.get(p["pair_key"], 0) / denom
                    rarity = 1.0 - freq if self.total_pairs_ else 0.0
                    rarities.append(rarity)
                    if self.total_pairs_ and self.pair_counts_.get(p["pair_key"], 0) == 0:
                        unknown += 1
                rarity_max = float(max(rarities))
                rarity_mean = float(np.mean(rarities))
            else:
                rarity_max = rarity_mean = 0.0
                unknown = 0
            cat, risk, expl, high_count = self._lookup_category(sig, pairs)
            recs.append({
                "journal_id": jid,
                "journal_pair_signature": sig,
                "journal_pair_rarity_max": rarity_max,
                "journal_pair_rarity_mean": rarity_mean,
                "journal_pair_unknown_count": int(unknown),
                "journal_pair_high_risk_count": int(high_count),
                "known_business_category": cat,
                "known_pair_risk_level": risk,
                "known_pair_explanation": expl,
                "rule_rare_journal_pair": bool(rarity_max >= self.rare_threshold and len(pairs) > 0),
                "rule_unknown_journal_pair": bool(unknown > 0),
                "rule_high_risk_journal_pair": bool(high_count > 0 or risk == "high"),
            })
        prof = pd.DataFrame(recs, columns=["journal_id", *pair_defaults.keys()])
        return out.merge(prof, on="journal_id", how="left")

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


def add_accounting_controls_and_pairs(
    df: pd.DataFrame,
    baseline_df: pd.DataFrame | None = None,
    balance_tolerance: float = 0.01,
    pair_dictionary_path: str | None = None,
    rare_pair_threshold: float = 0.98,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Add batch controls and journal pair intelligence to score/baseline frames."""
    score = add_batch_controls(df, balance_tolerance=balance_tolerance)
    train = add_batch_controls(baseline_df, balance_tolerance=balance_tolerance) if baseline_df is not None else None
    profiler = JournalPairProfiler(pair_dictionary_path, rare_threshold=rare_pair_threshold)
    fit_df = train if train is not None and not train.empty else score
    profiler.fit(fit_df)
    score = profiler.transform(score)
    if train is not None:
        train = profiler.transform(train)
    return score, train
