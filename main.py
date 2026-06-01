"""
main.py
-------
Anor GL Anomaly Detector — pipeline entry point.

Usage
-----
# Basic (defaults to data/raw/gl_sample.csv → outputs/)
python main.py

# Custom input/output
python main.py --input data/raw/client_gl.csv --output outputs/client_review.xlsx

# Tune contamination and approval limits per client
python main.py --input data/raw/client_gl.xlsx \\
               --contamination 0.05 \\
               --approval-limits 2500 10000 50000

# Docker
docker compose run --rm pipeline python main.py --input data/raw/client_gl.xlsx
"""

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import pandas as pd

from src.cleaning.clean_gl       import clean_gl_data
from src.dedupe.dedupe_engine    import apply_dedupe_checks
from src.features.cohort_stats   import CohortStatistics
from src.features.rarity_encoder import RarityEncoder
from src.features.time_flags     import add_time_flags
from src.features.control_flags  import add_control_flags
from src.features.supplier_profile  import SupplierProfiler
from src.features.benford           import BenfordAnalyser
from src.features.custom_features   import CustomFeatureBuilder
from src.config.schema_config       import PipelineConfig, ColumnMapper
from src.validation.substance_checker import SubstanceChecker
from src.models.score_model      import score_anomalies
from src.reporting.export_report import export_review_report
from src.rules.rule_engine       import apply_rules
from src.accounting.accounting_engine import standardize_accounting, add_accounting_controls_and_pairs


# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("anor")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Anor GL Anomaly Detector",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--config", "-c",
        default=None,
        help="Path to client JSON config file. "
             "Overrides --contamination, --approval-limits, --large-amount "
             "and adds column mapping + custom feature combos. "
             "See config/sample_config.json for format.",
    )
    p.add_argument(
        "--input", "-i",
        default="data/raw/gl_sample.csv",
        help="Path to raw GL file (.xlsx or .csv)",
    )
    p.add_argument(
        "--baseline",
        default=None,
        help="Optional historical baseline GL file used to fit encoders, supplier profiles, and IsolationForest. The --input file is then scored as the review period.",
    )
    p.add_argument(
        "--score-from",
        default=None,
        help="Optional YYYY-MM-DD lower bound for scoring rows from --input. Earlier rows become baseline training rows.",
    )
    p.add_argument(
        "--score-to",
        default=None,
        help="Optional YYYY-MM-DD upper bound for scoring rows from --input. Later rows are excluded from scoring.",
    )
    p.add_argument(
        "--output", "-o",
        default=None,
        help="Path for output Excel report. "
             "Defaults to outputs/<input_stem>_review.xlsx",
    )
    p.add_argument(
        "--contamination",
        type=float,
        default=0.03,
        help="IsolationForest contamination rate (0–0.5). "
             "Lower = fewer flags. Tune per client.",
    )
    p.add_argument(
        "--approval-limits",
        nargs="+",
        type=float,
        default=[2_500, 5_000, 10_000, 25_000, 50_000, 100_000],
        help="Approval thresholds (AUD) for sub-threshold splitting detection.",
    )
    p.add_argument(
        "--large-amount",
        type=float,
        default=100_000,
        help="Threshold for rule_large_amount flag.",
    )
    p.add_argument(
        "--sheet",
        default=None,
        help="Sheet name if input is .xlsx with multiple sheets.",
    )
    return p.parse_args()


# ── File loading ──────────────────────────────────────────────────────────────

def load_raw_file(file_path: str, sheet: str = None) -> pd.DataFrame:
    path = Path(file_path)

    if not path.exists():
        log.error(
            "File not found: %s\n"
            "  → Place your GL export under data/raw/ and re-run, or pass --input <path>",
            file_path,
        )
        sys.exit(1)

    ext = path.suffix.lower()

    if ext == ".xlsx":
        kwargs = {"sheet_name": sheet} if sheet else {}
        df = pd.read_excel(path, **kwargs)

    elif ext == ".csv":
        # Try UTF-8 first, fall back to latin-1 (common in Oracle/MYOB exports)
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            log.warning("UTF-8 decode failed — retrying with latin-1 encoding")
            df = pd.read_csv(path, encoding="latin-1")

    else:
        log.error("Unsupported file type: %s  (supported: .xlsx, .csv)", ext)
        sys.exit(1)

    return df


# ── Step timer ────────────────────────────────────────────────────────────────

class Step:
    """Context manager that logs step name and elapsed time."""
    def __init__(self, name: str):
        self.name = name
        self._t = None

    def __enter__(self):
        log.info("▶  %s", self.name)
        self._t = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        elapsed = time.perf_counter() - self._t
        if exc_type is None:
            log.info("✓  %s  (%.2fs)", self.name, elapsed)
        else:
            log.error("✗  %s failed  (%.2fs)", self.name, elapsed)
        return False


# ── Summary printer ───────────────────────────────────────────────────────────

def print_summary(df: pd.DataFrame, output_path: str, total_elapsed: float) -> None:
    from src.reporting.export_report import assign_risk_band
    df = assign_risk_band(df)
    total   = len(df)
    high    = (df["risk_band"] == "High").sum()
    medium  = (df["risk_band"] == "Medium").sum()
    low     = (df["risk_band"] == "Low").sum()
    dupes   = df["duplicate_flag"].sum() if "duplicate_flag" in df.columns else 0
    ml_high = (df["ml_anomaly_percentile"] >= 0.95).sum() if "ml_anomaly_percentile" in df.columns else 0

    log.info("")
    log.info("══════════════════════════════════════════")
    log.info("  Anor GL Anomaly Detector — Run Summary")
    log.info("══════════════════════════════════════════")
    log.info("  Lines processed : %d", total)
    log.info("  ── Risk bands ──────────────────────────")
    log.info("  High            : %d  (%.1f%%)", high,   100*high/max(total,1))
    log.info("  Medium          : %d  (%.1f%%)", medium, 100*medium/max(total,1))
    log.info("  Low             : %d  (%.1f%%)", low,    100*low/max(total,1))
    log.info("  ── Detection ───────────────────────────")
    log.info("  Duplicate flags : %d", dupes)
    log.info("  ML top 5%%      : %d", ml_high)
    log.info("  ── Output ──────────────────────────────")
    log.info("  Report          : %s", output_path)
    log.info("  Total time      : %.1fs", total_elapsed)
    log.info("══════════════════════════════════════════")
    log.info("")


# ── Feature engineering (inline to use improved modules) ─────────────────────

def build_all_features(
    df: pd.DataFrame,
    approval_limits: list[float],
    baseline_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Build features for the scoring frame, optionally fitting on a clean
    historical baseline first.

    This avoids using the review period itself as the history for cohort
    z-scores, rarity, and supplier profiles. If no baseline is supplied,
    the function falls back to fit_transform(df) for demo mode.
    """
    train = baseline_df.copy() if baseline_df is not None else df.copy()
    score = df.copy()

    # Layer 1: cohort z-scores
    cs = CohortStatistics(
        group_cols=["account_code", "cost_centre"],
        amount_col="amount_abs",
    )
    cs.fit(train)
    train = cs.transform(train)
    score = cs.transform(score)

    # Layer 2: rarity encoding
    re = RarityEncoder()
    re.fit(train)
    train = re.transform(train)
    score = re.transform(score)

    # Layer 3: time & SoD flags
    train = add_time_flags(train)
    score = add_time_flags(score)

    # Layer 4: control flags
    train = add_control_flags(train, approval_limits=approval_limits)
    score = add_control_flags(score, approval_limits=approval_limits)

    # Layer 5: per-supplier KDE / fixed-price / z-score
    sp = SupplierProfiler()
    sp.fit(train)
    train = sp.score(train)
    score = sp.score(score)

    # Layer 6: Benford at GL account level, fitted on training population
    ba = BenfordAnalyser()
    ba.analyse(train)
    train = ba.flag_lines(train)
    score = ba.flag_lines(score)

    for frame in (train, score):
        frame["description_length"] = frame["description"].str.len().fillna(0)

    return score, train if baseline_df is not None else None


# ── Pipeline ──────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # ── Load config (JSON file overrides CLI flags) ───────────────────────────
    if args.config:
        cfg = PipelineConfig.from_json(args.config)
        log.info("Config loaded from %s", args.config)
    else:
        cfg = PipelineConfig(
            approval_limits = args.approval_limits,
            contamination   = args.contamination,
            large_amount    = args.large_amount,
        )

    # Resolve output path
    if args.output is None:
        stem = Path(args.input).stem
        out_dir = Path("outputs")
        out_dir.mkdir(exist_ok=True)
        output_path = str(out_dir / f"{stem}_review.xlsx")
    else:
        output_path = args.output
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    log.info("Anor GL Anomaly Detector")
    log.info("  Input            : %s", args.input)
    if args.baseline:
        log.info("  Baseline         : %s", args.baseline)
    if args.score_from or args.score_to:
        log.info("  Score window     : %s → %s", args.score_from or "start", args.score_to or "end")
    log.info("  Output           : %s", output_path)
    log.info("  Config           : %s", args.config or "defaults")
    log.info("  Contamination    : %.3f", cfg.contamination)
    log.info("  Approval limits  : %s", cfg.approval_limits)
    if cfg.custom_combos:
        log.info("  Custom combos    : %d", len(cfg.custom_combos))
    if cfg.extra_raw_cols:
        log.info("  Extra raw cols   : %s", cfg.extra_raw_cols)
    log.info("  Sign convention  : %s", cfg.amount_sign_convention)
    log.info("  COA mapping      : %s", cfg.account_mapping_path)
    log.info("")

    t_start = time.perf_counter()

    # ── 1. Load ───────────────────────────────────────────────────────────────
    with Step("Load raw GL data"):
        raw_df = load_raw_file(args.input, sheet=args.sheet)
        log.info("   %d rows × %d columns", len(raw_df), len(raw_df.columns))

    # ── 2. Column mapping (client names → standard names) ─────────────────────
    with Step("Map column names"):
        mapper = ColumnMapper(cfg.column_map)
        raw_df = mapper.apply(raw_df)
        mapper.report()

    # ── 3. Clean ──────────────────────────────────────────────────────────────
    with Step("Clean & standardise"):
        clean_df = clean_gl_data(raw_df)
        clean_df = standardize_accounting(
            clean_df,
            account_mapping_path=cfg.account_mapping_path,
            amount_sign_convention=cfg.amount_sign_convention,
        )
        nulls = clean_df["posting_date"].isna().sum()
        if nulls:
            log.warning("   %d rows have unparseable posting_date", nulls)

    # ── 4. Optional baseline / score window split ─────────────────────────────
    baseline_clean_df = None
    if args.baseline:
        with Step("Load and clean historical baseline"):
            baseline_raw = load_raw_file(args.baseline, sheet=args.sheet)
            mapper = ColumnMapper(cfg.column_map)
            baseline_raw = mapper.apply(baseline_raw)
            baseline_clean_df = clean_gl_data(baseline_raw)
            baseline_clean_df = standardize_accounting(
                baseline_clean_df,
                account_mapping_path=cfg.account_mapping_path,
                amount_sign_convention=cfg.amount_sign_convention,
            )
            log.info("   %d baseline rows", len(baseline_clean_df))

    if args.score_from or args.score_to:
        with Step("Split baseline and scoring window"):
            start = pd.to_datetime(args.score_from) if args.score_from else pd.Timestamp.min
            end = pd.to_datetime(args.score_to) if args.score_to else pd.Timestamp.max
            in_window = clean_df["posting_date"].between(start, end, inclusive="both")
            derived_baseline = clean_df[~in_window].copy()
            score_clean_df = clean_df[in_window].copy()
            if baseline_clean_df is None:
                baseline_clean_df = derived_baseline
            else:
                baseline_clean_df = pd.concat([baseline_clean_df, derived_baseline], ignore_index=True)
            log.info("   %d baseline rows, %d scoring rows", len(baseline_clean_df), len(score_clean_df))
    else:
        score_clean_df = clean_df

    if score_clean_df.empty:
        log.error(
            "No scoring rows found. Check --score-from/--score-to, or pass an input file "
            "that contains rows in the requested review period."
        )
        sys.exit(1)

    # ── 5. Dedupe first: deterministic control gate before ML ────────────────
    with Step("Run dedupe gate (7 strategies)"):
        dedupe_df = apply_dedupe_checks(score_clean_df)
        log.info("   %d duplicate candidate(s)", dedupe_df["duplicate_flag"].sum())

    # ── 6. Feature engineering ────────────────────────────────────────────────
    with Step("Build features"):
        feature_df, baseline_feature_df = build_all_features(
            dedupe_df,
            approval_limits=cfg.approval_limits,
            baseline_df=baseline_clean_df,
        )
        feature_df, baseline_feature_df = add_accounting_controls_and_pairs(
            feature_df,
            baseline_df=baseline_feature_df,
            balance_tolerance=cfg.balance_tolerance,
            pair_dictionary_path=cfg.journal_pair_dictionary_path,
            rare_pair_threshold=cfg.rare_pair_threshold,
        )

    # ── 7. Rules after features so after-hours / threshold flags are counted ──
    with Step("Apply deterministic rules"):
        feature_df = apply_rules(feature_df, large_amount_threshold=cfg.large_amount)
        if baseline_feature_df is not None:
            baseline_feature_df = apply_rules(baseline_feature_df, large_amount_threshold=cfg.large_amount)
        breach_col = "risk_rule_breach_count" if "risk_rule_breach_count" in feature_df.columns else "rule_breach_count"
        breaches = (feature_df[breach_col] > 0).sum()
        log.info("   %d scoring lines breach at least one risk rule", breaches)

    # ── 8. Custom features (user-specified combos + raw cols) ─────────────────
    extra_feature_cols = []
    if cfg.custom_combos or cfg.extra_raw_cols:
        with Step("Build custom features"):
            builder = CustomFeatureBuilder(
                custom_combos  = cfg.custom_combos,
                extra_raw_cols = cfg.extra_raw_cols,
            )
            if baseline_feature_df is not None and not baseline_feature_df.empty:
                builder.fit(baseline_feature_df)
                baseline_feature_df = builder.transform(baseline_feature_df)
                feature_df = builder.transform(feature_df)
            else:
                feature_df = builder.fit_transform(feature_df)
            extra_feature_cols = builder.feature_columns
            log.info(
                "   %d custom feature(s) added: %s",
                len(extra_feature_cols), extra_feature_cols
            )

    # ── 8. Substance check (three-way match) — optional ───────────────────────
    po_path     = Path("data/raw/po_register.csv")
    grn_path    = Path("data/raw/grn_log.csv")
    vendor_path = Path("data/raw/approved_vendors.csv")
    budget_path = Path("data/raw/budget_tracker.csv")

    has_substance_data = any([
        po_path.exists(), grn_path.exists(),
        vendor_path.exists(), budget_path.exists()
    ])

    if has_substance_data:
        with Step("Economic substance check (three-way match)"):
            checker = SubstanceChecker()
            if po_path.exists():
                checker.load_po_register(str(po_path))
            if grn_path.exists():
                checker.load_grn_log(str(grn_path))
            if vendor_path.exists():
                checker.load_approved_vendors(str(vendor_path))
            if budget_path.exists():
                checker.load_budget_tracker(str(budget_path))

            feature_df = checker.check(feature_df)

            summary = checker.summary(feature_df)
            if not summary.empty:
                for _, row in summary.iterrows():
                    log.info(
                        "   %-25s : %d lines (%s)",
                        row["flag"], row["count"], row["pct_of_total"]
                    )
    else:
        log.info(
            "   Substance check skipped — no supplementary data found in data/raw/. "
            "Add po_register.csv, grn_log.csv, approved_vendors.csv, or "
            "budget_tracker.csv to enable three-way matching."
        )

    # ── 9. ML scoring ─────────────────────────────────────────────────────────
    with Step("Score anomalies (IsolationForest)"):
        scored_df = score_anomalies(
            feature_df,
            contamination      = cfg.contamination,
            extra_feature_cols = extra_feature_cols,
            train_df           = baseline_feature_df,
        )
        top5 = (scored_df["ml_anomaly_percentile"] >= 0.95).sum()
        n_features = scored_df.attrs.get("features_used", "?")
        log.info("   %d lines in top 5%% anomaly score", top5)
        log.info("   %s features fed to model", n_features)

    # ── 10. Export ────────────────────────────────────────────────────────────
    with Step("Export review report"):
        export_review_report(scored_df, output_path)

    print_summary(scored_df, output_path, time.perf_counter() - t_start)


if __name__ == "__main__":
    main()
