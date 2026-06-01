"""
explorer.py
-----------
Stage-aware exploratory diagnostics for the GL anomaly detector.

The explorer supports three practical review stages:

raw       : after column mapping + cleaning. Use this to assess data quality,
            missingness, cardinality, skew, and raw categorical relationships.
featured  : after dedupe + feature engineering + deterministic rules. Use this
            to check whether engineered features and rule flags have signal.
scored    : after ML scoring. Use this to compare High / Medium / Low review
            populations and decide what should be tuned.

The output is intentionally config-aware: suggestions that are already covered
by built-in features or the current config are labelled rather than repeated.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore", category=RuntimeWarning)

NUMERIC_COLS = [
    "amount", "amount_abs", "log_amount", "log_amount_zscore",
    "supplier_gl_rarity", "supplier_cc_rarity", "gl_cc_rarity",
    "user_amount_band_rarity", "threshold_proximity", "round_dollar_score",
    "description_length", "days_since_invoice", "hour_of_day", "day_of_week",
    "supplier_anomaly_score", "ml_anomaly_score", "ml_anomaly_percentile",
    "standard_debit_amount", "standard_credit_amount", "signed_amount_standard",
    "batch_balance_diff", "batch_line_count", "debit_gl_count", "credit_gl_count",
    "journal_pair_count", "batch_equation_diff", "journal_pair_rarity_max",
    "journal_pair_rarity_mean", "journal_pair_unknown_count", "journal_pair_high_risk_count",
]

CATEGORICAL_COLS = [
    "account_code", "cost_centre", "supplier_id", "supplier_name", "je_type",
    "prepared_by", "approved_by", "source_system", "debit_credit",
    "account_type", "normal_balance", "posting_direction", "journal_structure_type",
    "known_business_category", "known_pair_risk_level",
]

FLAG_COLS = [
    "duplicate_flag", "rule_breach_count", "risk_rule_breach_count",
    "is_after_hours", "is_weekend",
    "is_same_user_approve", "is_manual_je", "is_reversal", "is_round_dollar",
    "is_near_threshold", "supplier_anomaly_flag", "benford_gl_flagged",
    "rule_batch_unbalanced", "rule_accounting_equation_unbalanced",
    "rule_complex_journal_structure", "rule_rare_journal_pair",
    "rule_unknown_journal_pair", "rule_high_risk_journal_pair",
    "rule_unknown_posting_direction", "rule_incomplete_account_mapping",
]

RISK_COLS = ["risk_band", "ml_anomaly_percentile"]
MAX_CARDINALITY = 200
MI_THRESHOLD = 0.05

# Built-in pair / combo features already produced by the pipeline.
BUILTIN_COMBOS: dict[tuple[str, ...], str] = {
    tuple(sorted(("supplier_id", "account_code"))): "supplier_gl_rarity",
    tuple(sorted(("supplier_name", "account_code"))): "supplier_gl_rarity",
    tuple(sorted(("supplier_id", "cost_centre"))): "supplier_cc_rarity",
    tuple(sorted(("supplier_name", "cost_centre"))): "supplier_cc_rarity",
    tuple(sorted(("account_code", "cost_centre"))): "gl_cc_rarity",
    tuple(sorted(("prepared_by", "amount_band"))): "user_amount_band_rarity",
}

BUILTIN_RAW_FREQ = {
    "amount", "amount_abs", "log_amount", "log_amount_zscore", "hour_of_day",
    "day_of_week", "description_length", "days_since_invoice",
}

REDUNDANT_CATEGORICAL_PAIRS = {
    tuple(sorted(("supplier_id", "supplier_name"))),
}

MODEL_OUTPUT_COLS = {"ml_anomaly_score", "ml_anomaly_rank", "ml_anomaly_percentile", "risk_band"}
DERIVED_ACCOUNTING_CATEGORICALS = {"account_type", "normal_balance", "posting_direction", "journal_structure_type", "known_business_category", "known_pair_risk_level"}
BINARY_OR_FLAG_PREFIXES = ("is_", "rule_", "duplicate_", "benford_", "supplier_anomaly_flag")


@dataclass
class ConfigAwareness:
    custom_combos: list[list[str]]
    extra_raw_cols: list[str]

    @classmethod
    def from_config(cls, cfg=None) -> "ConfigAwareness":
        if cfg is None:
            return cls([], [])
        return cls(
            custom_combos=list(getattr(cfg, "custom_combos", []) or []),
            extra_raw_cols=list(getattr(cfg, "extra_raw_cols", []) or []),
        )

    @property
    def custom_combo_keys(self) -> set[tuple[str, ...]]:
        return {tuple(sorted(c)) for c in self.custom_combos}


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramér's V for categorical association."""
    valid = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(valid) < 2:
        return 0.0
    contingency = pd.crosstab(valid["x"], valid["y"])
    if contingency.empty or min(contingency.shape) < 2:
        return 0.0
    chi2, _, _, _ = stats.chi2_contingency(contingency)
    n = contingency.to_numpy().sum()
    if n <= 1:
        return 0.0
    r, k = contingency.shape
    phi2 = chi2 / n
    phi2_corr = max(0, phi2 - (k - 1) * (r - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    k_corr = k - (k - 1) ** 2 / (n - 1)
    denom = min(r_corr - 1, k_corr - 1)
    return float(np.sqrt(phi2_corr / denom)) if denom > 0 else 0.0


def _available(df: pd.DataFrame, cols: Iterable[str]) -> list[str]:
    return [c for c in cols if c in df.columns]


class GLExplorer:
    """Stage-aware GL EDA and feature diagnostics."""

    def __init__(self, stage: str = "raw", config=None, verbose: bool = True):
        self.stage = stage
        self.verbose = verbose
        self.config = ConfigAwareness.from_config(config)

    # Public API -------------------------------------------------------------

    def run(self, df: pd.DataFrame) -> None:
        report = self.report(df)
        self._print_report(report)

    def report(self, df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        quality = self._quality(df)
        distributions = self._numeric_distributions(df)
        categorical = self._categorical_profiles(df)
        corr = self._numeric_correlations(df)
        cv = self._cramers_matrix(df)
        target = self._target_correlations(df)
        mi = self._mutual_information(df)
        risk = self._risk_band_profile(df)
        suggestions = pd.DataFrame(self._generate_suggestions(df, corr, cv, target, mi, risk))
        return {
            "quality": quality,
            "distributions": distributions,
            "categorical": categorical,
            "correlations": corr,
            "cramers_v": cv,
            "target_corr": target,
            "mutual_info": mi,
            "risk_profile": risk,
            "suggestions": suggestions,
        }

    def suggest(self, df: pd.DataFrame) -> list[dict]:
        suggestions = self.report(df)["suggestions"]
        records = suggestions.to_dict("records") if not suggestions.empty else []
        self._section("Feature / config suggestions")
        if not records:
            print("  No high-confidence suggestions found for this stage.")
        for i, s in enumerate(records, 1):
            status = s.get("status", "candidate")
            print(f"  {i:2d}. [{s.get('priority','').upper()} · {status}] {s.get('feature')}")
            print(f"      Why: {s.get('reason')}")
            print(f"      How: {s.get('implementation')}\n")
        return records

    def suggested_config_patch(self, suggestions: list[dict]) -> dict:
        """Return JSON patch values that can be copied into config/*.json."""
        combos = []
        raw_cols = []
        for s in suggestions:
            if s.get("status") != "candidate":
                continue
            if s.get("type") == "interaction_rarity" and s.get("columns"):
                combo = list(s["columns"])
                if combo not in combos:
                    combos.append(combo)
            if s.get("type") == "frequency_encoding" and s.get("column"):
                col = s["column"]
                if col not in raw_cols:
                    raw_cols.append(col)
        return {"custom_combos": combos, "extra_raw_cols": raw_cols}

    # Reports ----------------------------------------------------------------

    def _quality(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        n = max(len(df), 1)
        for col in df.columns:
            s = df[col]
            n_unique = s.nunique(dropna=True)
            rows.append({
                "column": col,
                "dtype": str(s.dtype),
                "n_missing": int(s.isna().sum()),
                "pct_missing": round(100 * s.isna().sum() / n, 1),
                "n_unique": int(n_unique),
                "cardinality": "high" if n_unique > 100 else "medium" if n_unique > 10 else "low",
            })
        return pd.DataFrame(rows).sort_values(["pct_missing", "n_unique"], ascending=[False, False])

    def _numeric_distributions(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for col in _available(df, NUMERIC_COLS + list(df.select_dtypes(include=[np.number]).columns)):
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if len(s) < 3:
                continue
            rows.append({
                "column": col,
                "mean": round(float(s.mean()), 4),
                "median": round(float(s.median()), 4),
                "std": round(float(s.std()), 4),
                "skew": round(float(s.skew()), 3),
                "kurtosis": round(float(s.kurtosis()), 3),
                "pct_zero": round(float((s == 0).mean() * 100), 1),
                "log_transform_recommended": bool(abs(s.skew()) > 1.5 and col not in {"log_amount", "log_amount_zscore"}),
            })
        out = pd.DataFrame(rows).drop_duplicates("column")
        return out.sort_values("skew", key=lambda x: x.abs(), ascending=False) if not out.empty else out

    def _categorical_profiles(self, df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for col in _available(df, CATEGORICAL_COLS):
            s = df[col].fillna("__missing__").astype(str)
            vc = s.value_counts()
            rows.append({
                "column": col,
                "n_unique": int(s.nunique()),
                "top_value": vc.index[0] if len(vc) else "",
                "top_pct": round(100 * float(vc.iloc[0]) / max(len(s), 1), 1) if len(vc) else 0,
                "entropy": round(float(stats.entropy(vc / vc.sum())), 3) if len(vc) else 0,
            })
        return pd.DataFrame(rows).sort_values("n_unique", ascending=False) if rows else pd.DataFrame()

    def _numeric_correlations(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = _available(df, NUMERIC_COLS)
        if len(cols) < 2:
            return pd.DataFrame()
        return df[cols].apply(pd.to_numeric, errors="coerce").corr(method="spearman")

    def _cramers_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = [c for c in _available(df, CATEGORICAL_COLS) if df[c].nunique(dropna=True) <= MAX_CARDINALITY]
        if len(cols) < 2:
            return pd.DataFrame()
        mat = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
        for a, b in combinations(cols, 2):
            v = cramers_v(df[a].astype(str), df[b].astype(str))
            mat.loc[a, b] = mat.loc[b, a] = round(v, 4)
        return mat

    def _target_correlations(self, df: pd.DataFrame) -> pd.DataFrame:
        targets = _available(df, FLAG_COLS + RISK_COLS)
        features = _available(df, NUMERIC_COLS)
        rows = []
        for target in targets:
            y = pd.to_numeric(df[target], errors="coerce").fillna(0)
            if y.nunique() < 2:
                continue
            for feat in features:
                if feat == target:
                    continue
                x = pd.to_numeric(df[feat], errors="coerce").fillna(0)
                if x.nunique() < 2:
                    continue
                try:
                    r, p = stats.spearmanr(x, y)
                    if np.isfinite(r):
                        rows.append({
                            "target": target,
                            "feature": feat,
                            "spearman_r": round(float(r), 4),
                            "p_value": round(float(p), 4),
                            "significant": bool(p < 0.05),
                        })
                except Exception:
                    continue
        out = pd.DataFrame(rows)
        return out.sort_values("spearman_r", key=lambda x: x.abs(), ascending=False) if not out.empty else out

    def _mutual_information(self, df: pd.DataFrame) -> pd.DataFrame:
        target_col = (
            "risk_rule_breach_count"
            if "risk_rule_breach_count" in df.columns
            else "rule_breach_count"
            if "rule_breach_count" in df.columns
            else "duplicate_flag"
            if "duplicate_flag" in df.columns
            else None
        )
        if target_col is None:
            return pd.DataFrame()
        y = (pd.to_numeric(df[target_col], errors="coerce").fillna(0) > 0).astype(int)
        if y.nunique() < 2:
            return pd.DataFrame()

        feature_cols, x_parts, discrete = [], [], []
        for col in _available(df, NUMERIC_COLS):
            feature_cols.append(col)
            x_parts.append(pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy().reshape(-1, 1))
            discrete.append(False)
        for col in _available(df, CATEGORICAL_COLS):
            if df[col].nunique(dropna=True) > MAX_CARDINALITY:
                continue
            enc = LabelEncoder().fit_transform(df[col].fillna("__missing__").astype(str))
            feature_cols.append(f"{col}__encoded")
            x_parts.append(enc.reshape(-1, 1))
            discrete.append(True)
        if not x_parts:
            return pd.DataFrame()
        scores = mutual_info_classif(np.hstack(x_parts), y, discrete_features=discrete, random_state=42)
        out = pd.DataFrame({"feature": feature_cols, "mutual_info": np.round(scores, 4)})
        out["target"] = target_col
        out["worth_engineering"] = out["mutual_info"] >= MI_THRESHOLD
        return out.sort_values("mutual_info", ascending=False)

    def _risk_band_profile(self, df: pd.DataFrame) -> pd.DataFrame:
        """Profile numeric signals by final risk band or a deterministic proxy band.

        In the featured stage the model has not scored records yet, so there is
        no true risk_band. Returning an empty table hides useful diagnostics. For
        that stage we derive a conservative review proxy from deterministic
        signals only: duplicate flags and rule breach counts. The column is still
        named risk_band in the returned profile so downstream printing/export
        remains simple, but the profile_source field makes the distinction clear.
        """
        profile_source = "risk_band"
        if "risk_band" in df.columns:
            tmp = df.copy()
        elif "ml_anomaly_percentile" in df.columns:
            # Derive a light-weight band for scored stage when export has not run.
            tmp = df.copy()
            tmp["risk_band"] = pd.cut(
                tmp["ml_anomaly_percentile"],
                bins=[-np.inf, 0.80, 0.95, np.inf],
                labels=["Low", "Medium", "High"],
            ).astype(str)
            profile_source = "ml_anomaly_percentile_proxy"
        elif {"risk_rule_breach_count", "rule_breach_count", "duplicate_flag"}.intersection(df.columns):
            # Featured-stage proxy: useful before ML scoring, not a final risk label.
            tmp = df.copy()
            rule_count_col = "risk_rule_breach_count" if "risk_rule_breach_count" in tmp.columns else "rule_breach_count"
            rule_count = pd.to_numeric(tmp.get(rule_count_col, 0), errors="coerce").fillna(0)
            duplicate = tmp.get("duplicate_flag", False)
            if not isinstance(duplicate, pd.Series):
                duplicate = pd.Series(bool(duplicate), index=tmp.index)
            duplicate = duplicate.fillna(False).astype(bool)
            tmp["risk_band"] = np.select(
                [duplicate | (rule_count >= 3), rule_count >= 1],
                ["RuleHigh", "RuleMedium"],
                default="RuleLow",
            )
            profile_source = "deterministic_rule_proxy"
        else:
            return pd.DataFrame()

        numeric = _available(tmp, NUMERIC_COLS)
        if not numeric:
            return pd.DataFrame()
        rows = []
        band_order = ["High", "Medium", "Low", "RuleHigh", "RuleMedium", "RuleLow"]
        observed = [b for b in band_order if b in set(tmp["risk_band"].astype(str))]
        remaining = [b for b in tmp["risk_band"].dropna().astype(str).unique().tolist() if b not in observed]
        for band in observed + remaining:
            grp = tmp[tmp["risk_band"].astype(str) == band]
            for col in numeric:
                s = pd.to_numeric(grp[col], errors="coerce").dropna()
                if len(s):
                    rows.append({
                        "risk_band": band,
                        "profile_source": profile_source,
                        "feature": col,
                        "mean": round(float(s.mean()), 4),
                        "median": round(float(s.median()), 4),
                        "n": int(len(s)),
                    })
        return pd.DataFrame(rows)

    # Suggestions -------------------------------------------------------------

    def _generate_suggestions(self, df, corr_df, cv_df, target_df, mi_df, risk_df) -> list[dict]:
        suggestions: list[dict] = []

        # Strong categorical pairs -> combo rarity, but label built-ins/configured combos.
        if not cv_df.empty:
            for a, b in combinations(cv_df.index.tolist(), 2):
                v = float(cv_df.loc[a, b])
                if v < 0.30:
                    continue
                key = tuple(sorted((a, b)))
                feature = f"{a}__{b}__rarity"
                status = "candidate"
                implementation = f"Add ['{a}', '{b}'] to custom_combos in config JSON."
                if key in REDUNDANT_CATEGORICAL_PAIRS:
                    status = "diagnostic"
                    implementation = "Do not add as a model feature: this is an identifier/name mapping, not behavioural risk signal."
                elif a in DERIVED_ACCOUNTING_CATEGORICALS or b in DERIVED_ACCOUNTING_CATEGORICALS:
                    status = "diagnostic"
                    implementation = "Already produced by the accounting-aware layer. Use for explanation/rules, not as an extra config combo."
                elif key in BUILTIN_COMBOS:
                    status = "already_builtin"
                    feature = BUILTIN_COMBOS[key]
                    implementation = f"Already covered by built-in feature '{feature}'. No config change needed."
                elif key in self.config.custom_combo_keys or feature in df.columns:
                    status = "already_configured"
                    implementation = "Already present in current config or DataFrame."
                suggestions.append({
                    "feature": feature,
                    "type": "interaction_rarity",
                    "priority": "high" if v >= 0.50 and status == "candidate" else "low" if status == "diagnostic" else "medium",
                    "status": status,
                    "columns": [a, b],
                    "reason": f"Cramér's V = {v:.3f} between {a} and {b}; the combination is structurally informative for GL review.",
                    "implementation": implementation,
                    "cramers_v": round(v, 4),
                    "stage": self.stage,
                })

        # MI -> raw frequency features.
        if not mi_df.empty:
            for _, row in mi_df[mi_df["worth_engineering"]].iterrows():
                feat = row["feature"]
                if not feat.endswith("__encoded"):
                    continue
                base = feat.replace("__encoded", "")
                out_col = f"{base}__freq"
                if base in DERIVED_ACCOUNTING_CATEGORICALS:
                    continue
                status = "candidate"
                impl = f"Add '{base}' to extra_raw_cols in config JSON."
                if base in self.config.extra_raw_cols or out_col in df.columns:
                    status = "already_configured"
                    impl = "Already frequency-encoded by current config."
                suggestions.append({
                    "feature": out_col,
                    "type": "frequency_encoding",
                    "priority": "high" if float(row["mutual_info"]) >= 0.10 and status == "candidate" else "medium",
                    "status": status,
                    "column": base,
                    "reason": f"{base} has mutual information {row['mutual_info']:.4f} with {row.get('target', 'a rule flag')}.",
                    "implementation": impl,
                    "mutual_info": float(row["mutual_info"]),
                    "stage": self.stage,
                })

        # Featured/scored stages: features correlated with risk or rules but absent from model.
        if not target_df.empty and self.stage in {"featured", "scored"}:
            try:
                from src.models.score_model import FEATURE_COLUMNS
            except Exception:
                FEATURE_COLUMNS = []
            for _, row in target_df.iterrows():
                if abs(float(row["spearman_r"])) < 0.15 or not bool(row["significant"]):
                    continue
                feat = row["feature"]
                if feat in FEATURE_COLUMNS or feat in self.config.extra_raw_cols or feat in MODEL_OUTPUT_COLS:
                    continue
                if feat in {"amount", "amount_abs"} and {"log_amount", "log_amount_zscore"}.intersection(FEATURE_COLUMNS):
                    # Raw amount correlating with risk is expected; the model already uses a safer log/z-score form.
                    continue
                suggestions.append({
                    "feature": feat,
                    "type": "model_feature_review",
                    "priority": "medium",
                    "status": "candidate",
                    "reason": f"{feat} correlates with {row['target']} (Spearman r={row['spearman_r']:+.3f}). Review whether it should enter the model or explanation layer.",
                    "implementation": "Add to FEATURE_COLUMNS only after business review; otherwise use as a reason-code-only signal.",
                    "spearman_r": float(row["spearman_r"]),
                    "stage": self.stage,
                })

        # Skewed raw numerics -> diagnostic only, not config patch.
        dist = self._numeric_distributions(df)
        if not dist.empty:
            for _, row in dist[dist["log_transform_recommended"]].head(5).iterrows():
                col = row["column"]
                s_vals = pd.to_numeric(df[col], errors="coerce").dropna()
                if col.startswith("log_") or col in MODEL_OUTPUT_COLS or col.startswith(BINARY_OR_FLAG_PREFIXES) or s_vals.nunique() <= 2:
                    continue
                suggestions.append({
                    "feature": f"log_{col}",
                    "type": "log_transform",
                    "priority": "low",
                    "status": "diagnostic",
                    "reason": f"{col} is highly skewed (skew={row['skew']:.2f}); log transform may stabilise z-score/KDE logic.",
                    "implementation": f"Consider np.log1p(abs({col})) if this field becomes a model input.",
                    "skew": float(row["skew"]),
                    "stage": self.stage,
                })

        # Remove exact duplicates, preserving useful status variants.
        seen, deduped = set(), []
        priority_order = {"high": 0, "medium": 1, "low": 2}
        status_order = {"candidate": 0, "diagnostic": 1, "already_configured": 2, "already_builtin": 3}
        for s in sorted(suggestions, key=lambda x: (priority_order.get(x.get("priority"), 9), status_order.get(x.get("status"), 9), x.get("feature", ""))):
            key = (s.get("feature"), s.get("type"), s.get("status"))
            if key not in seen:
                seen.add(key)
                deduped.append(s)
        return deduped[:30]

    # Printing ---------------------------------------------------------------

    def _print_report(self, report: dict[str, pd.DataFrame]) -> None:
        self._section(f"1. Data quality · stage={self.stage}")
        self._print_table(report["quality"].head(15), ["column", "dtype", "pct_missing", "n_unique", "cardinality"])

        self._section("2. Numeric distributions")
        self._print_table(report["distributions"].head(15), ["column", "skew", "pct_zero", "log_transform_recommended"])

        self._section("3. Categorical profiles")
        self._print_table(report["categorical"].head(15), ["column", "n_unique", "top_value", "top_pct", "entropy"])

        self._section("4. Strong categorical associations")
        pairs = []
        cv = report["cramers_v"]
        if not cv.empty:
            for a, b in combinations(cv.index.tolist(), 2):
                v = float(cv.loc[a, b])
                if v >= 0.30:
                    pairs.append({"col_a": a, "col_b": b, "cramers_v": round(v, 4)})
        self._print_table(pd.DataFrame(pairs).sort_values("cramers_v", ascending=False).head(20) if pairs else pd.DataFrame(), ["col_a", "col_b", "cramers_v"])

        self._section("5. Target / rule correlations")
        self._print_table(report["target_corr"].head(20), ["target", "feature", "spearman_r", "p_value", "significant"])

        self._section("6. Mutual information")
        self._print_table(report["mutual_info"].head(20), ["target", "feature", "mutual_info", "worth_engineering"])

        if self.stage in {"featured", "scored"}:
            title = "7. Risk-band profile" if self.stage == "scored" else "7. Deterministic risk-proxy profile"
            self._section(title)
            self._print_table(report["risk_profile"].head(20), ["risk_band", "profile_source", "feature", "mean", "median", "n"])

        self._section("8. Suggestions")
        sug = report["suggestions"]
        self._print_table(sug[[c for c in ["priority", "status", "feature", "type", "reason"] if c in sug.columns]].head(20) if not sug.empty else sug, None)

    def _section(self, title: str) -> None:
        if self.verbose:
            print(f"\n{'─' * 72}\n  {title}\n{'─' * 72}\n")

    @staticmethod
    def _print_table(df: pd.DataFrame, cols: list[str] | None = None) -> None:
        if df is None or df.empty:
            print("  No data available for this section.")
            return
        view = df[cols] if cols else df
        print(view.to_string(index=False, max_colwidth=88))


def save_suggestions_csv(suggestions: list[dict], path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(suggestions).to_csv(out, index=False)


def save_config_patch(patch: dict, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(patch, indent=2), encoding="utf-8")
