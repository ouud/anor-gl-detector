"""
run_eda.py
----------
Stage-aware EDA for Anor GL.

Examples
--------
Raw data quality and combo discovery:
    python run_eda.py --input data/raw/gl_sample.csv --stage raw

Feature diagnostics after dedupe/features/rules:
    python run_eda.py --input data/raw/gl_sample.csv --stage featured

Scored diagnostics after IsolationForest:
    python run_eda.py --input data/raw/gl_sample.csv --stage scored

Generate config patch from suggestions:
    python run_eda.py --input data/raw/gl_sample.csv --stage raw \
        --suggest-only --output outputs/eda_suggestions.csv \
        --config-output outputs/suggested_config_patch.json
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from src.cleaning.clean_gl import clean_gl_data
from src.config.schema_config import ColumnMapper, PipelineConfig
from src.dedupe.dedupe_engine import apply_dedupe_checks
from src.eda.explorer import GLExplorer, save_config_patch, save_suggestions_csv
from src.features.custom_features import CustomFeatureBuilder
from src.models.score_model import score_anomalies
from src.reporting.export_report import assign_risk_band
from src.rules.rule_engine import apply_rules
from src.accounting.accounting_engine import standardize_accounting, add_accounting_controls_and_pairs
from main import build_all_features, load_raw_file

logging.basicConfig(level=logging.WARNING, format="%(levelname)-8s  %(message)s")


def configure_console_encoding() -> None:
    """Keep rich EDA labels printable on Windows legacy code pages."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Anor GL stage-aware EDA",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", "-i", required=True, help="Raw GL file (.xlsx or .csv)")
    p.add_argument("--stage", choices=["raw", "featured", "scored"], default="raw", help="EDA stage to run")
    p.add_argument("--config", "-c", default=None, help="Optional client config JSON")
    p.add_argument("--baseline", default=None, help="Optional historical baseline file for featured/scored stages")
    p.add_argument("--score-from", default=None, help="Optional score-window start date when using one file")
    p.add_argument("--score-to", default=None, help="Optional score-window end date when using one file")
    p.add_argument("--sheet", default=None, help="Excel sheet name")
    p.add_argument("--output", "-o", default=None, help="Save suggestions CSV")
    p.add_argument("--config-output", default=None, help="Save suggested config patch JSON")
    p.add_argument("--suggest-only", action="store_true", help="Only print suggestions")
    return p.parse_args()


def _load_clean(path: str, cfg: PipelineConfig, sheet: str | None = None) -> pd.DataFrame:
    raw = load_raw_file(path, sheet=sheet)
    raw = ColumnMapper(cfg.column_map).apply(raw)
    clean = clean_gl_data(raw)
    return standardize_accounting(
        clean,
        account_mapping_path=cfg.account_mapping_path,
        amount_sign_convention=cfg.amount_sign_convention,
    )


def _split_score_window(clean_df: pd.DataFrame, score_from: str | None, score_to: str | None) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    if not score_from and not score_to:
        return None, clean_df
    start = pd.to_datetime(score_from) if score_from else pd.Timestamp.min
    end = pd.to_datetime(score_to) if score_to else pd.Timestamp.max
    in_window = clean_df["posting_date"].between(start, end, inclusive="both")
    return clean_df.loc[~in_window].copy(), clean_df.loc[in_window].copy()


def build_stage_frame(args: argparse.Namespace, cfg: PipelineConfig) -> pd.DataFrame:
    clean = _load_clean(args.input, cfg, args.sheet)
    derived_baseline, score_clean = _split_score_window(clean, args.score_from, args.score_to)

    if args.stage == "raw":
        return score_clean

    baseline_clean = None
    if args.baseline:
        baseline_clean = _load_clean(args.baseline, cfg, args.sheet)
    if derived_baseline is not None:
        baseline_clean = derived_baseline if baseline_clean is None else pd.concat([baseline_clean, derived_baseline], ignore_index=True)

    dedupe_df = apply_dedupe_checks(score_clean)
    feature_df, baseline_feature_df = build_all_features(dedupe_df, cfg.approval_limits, baseline_df=baseline_clean)
    feature_df, baseline_feature_df = add_accounting_controls_and_pairs(
        feature_df,
        baseline_df=baseline_feature_df,
        balance_tolerance=cfg.balance_tolerance,
        pair_dictionary_path=cfg.journal_pair_dictionary_path,
        rare_pair_threshold=cfg.rare_pair_threshold,
    )
    feature_df = apply_rules(feature_df, large_amount_threshold=cfg.large_amount)
    if baseline_feature_df is not None:
        baseline_feature_df = apply_rules(baseline_feature_df, large_amount_threshold=cfg.large_amount)

    extra_feature_cols = []
    if cfg.custom_combos or cfg.extra_raw_cols:
        builder = CustomFeatureBuilder(cfg.custom_combos, cfg.extra_raw_cols)
        if baseline_feature_df is not None and not baseline_feature_df.empty:
            builder.fit(baseline_feature_df)
            baseline_feature_df = builder.transform(baseline_feature_df)
            feature_df = builder.transform(feature_df)
        else:
            feature_df = builder.fit_transform(feature_df)
        extra_feature_cols = builder.feature_columns

    if args.stage == "featured":
        return feature_df

    scored = score_anomalies(
        feature_df,
        contamination=cfg.contamination,
        extra_feature_cols=extra_feature_cols,
        train_df=baseline_feature_df,
    )
    return assign_risk_band(scored)


def main() -> None:
    configure_console_encoding()
    args = parse_args()
    cfg = PipelineConfig.from_json(args.config) if args.config else PipelineConfig()

    print(f"\n  Anor GL Explorer · stage={args.stage} · {args.input}\n")
    df = build_stage_frame(args, cfg)
    print(f"  Prepared frame: {len(df):,} rows × {len(df.columns)} columns\n")

    exp = GLExplorer(stage=args.stage, config=cfg)
    suggestions = exp.suggest(df) if args.suggest_only else exp.report(df)["suggestions"].to_dict("records")
    if not args.suggest_only:
        exp.run(df)

    if args.output and suggestions:
        save_suggestions_csv(suggestions, args.output)
        print(f"\n  Suggestions saved to: {args.output}")

    if args.config_output:
        patch = exp.suggested_config_patch(suggestions)
        save_config_patch(patch, args.config_output)
        print(f"  Suggested config patch saved to: {args.config_output}")


if __name__ == "__main__":
    main()
