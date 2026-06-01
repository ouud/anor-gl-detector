# Anor GL Anomaly Detector

Unsupervised GL anomaly and duplicate-risk review prioritisation pipeline for finance teams.

This project is designed for portfolio/demo use and finance transformation prototyping. It prioritises journal/AP lines for review using deterministic accounting controls, duplicate gates, journal-structure intelligence, and statistical anomaly scoring.

## What this version does

Pipeline order:

```text
load → column mapping → clean → accounting standardisation → dedupe gate → feature engineering → accounting controls & journal pairs → deterministic rules → IsolationForest scoring → Excel review report
```

Key controls and features:

- Deterministic duplicate gate before ML
- Exact duplicate detection using **signed amount** to avoid false matching accrual/reversal pairs
- Near-duplicate pair marking with matched entry IDs
- Normalised invoice number matching for invoice reuse and supplier alias cases
- Optional historical baseline fitting to avoid contaminating supplier profiles and rarity statistics with the current review period
- Accounting-aware standardisation for GL exports with or without debit/credit columns
- Chart-of-accounts mapping for `account_type` and `normal_balance`
- Supports amount sign conventions: `debit_positive`, `credit_positive`, and `normal_balance_positive`
- Batch balance checks: total debit vs total credit
- Accounting equation movement checks
- Complex journal structure flags: one-to-one, one-to-many, many-to-one, many-to-many, unknown
- Debit-credit GL pair frequency profiling from baseline journals
- Business dictionary for routine and high-risk debit-credit GL combinations
- IsolationForest score, risk banding, human-readable reasons, and Excel reviewer disposition tracker
- Stage-aware EDA: `raw`, `featured`, and `scored` diagnostics
- Config-aware feature suggestions that avoid recommending features already built into the pipeline

## Quick start: local Python

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python scripts/generate_sample_data.py
python main.py --input data/raw/gl_sample.csv --output outputs/gl_sample_review.xlsx
pytest -q
```

## Quick start: Docker

```bash
docker compose build
docker compose run --rm pipeline
```

The report will be written to:

```text
outputs/gl_sample_review.xlsx
```

## Accounting-aware configuration

The default demo config uses:

```json
{
  "account_mapping_path": "config/chart_of_accounts_sample.csv",
  "amount_sign_convention": "debit_positive",
  "balance_tolerance": 0.01,
  "journal_pair_dictionary_path": "config/journal_pair_categories_sample.csv",
  "rare_pair_threshold": 0.98
}
```

The default `debit_positive` convention means positive amounts are treated as debits and negative amounts as credits when no explicit debit/credit column exists.

Use `normal_balance_positive` when your GL export has no debit/credit column and the sign means movement in the account's normal balance direction:

```text
asset / expense:       positive = debit,  negative = credit
liability / equity / revenue: positive = credit, negative = debit
```

Use `debit_positive` when positive amount always means debit and negative amount always means credit.

The chart of accounts file should include:

```text
account_code, account_name, account_type, normal_balance
```

The journal pair dictionary can classify routine or high-risk debit-credit patterns, for example:

```text
DR:6200|CR:2000 → standard AP invoice
DR:5000,5100|CR:2200,2300 → payroll journal
expense → suspense → high-risk suspense expense
```

## Using a historical baseline

For a more realistic review, fit historical patterns on a baseline and score only the current review period:

```bash
python main.py \
  --baseline data/raw/fy25_gl.csv \
  --input data/raw/current_month_gl.csv \
  --output outputs/current_month_review.xlsx
```

Alternatively, use one file and split it by posting date:

```bash
python main.py \
  --input data/raw/full_gl.csv \
  --score-from 2026-04-01 \
  --score-to 2026-04-30 \
  --output outputs/april_review.xlsx
```

Rows outside the scoring window become the training baseline.

## Stage-aware EDA

EDA is split into three stages so feature engineering is no longer guesswork:

```bash
# 1) Raw-stage diagnostics: data quality, missingness, cardinality, raw categorical associations
python run_eda.py --input data/raw/gl_sample.csv --stage raw

# 2) Featured-stage diagnostics: after dedupe + features + accounting controls + deterministic rules
python run_eda.py --input data/raw/gl_sample.csv --stage featured

# 3) Scored-stage diagnostics: after IsolationForest scoring and risk banding
python run_eda.py --input data/raw/gl_sample.csv --stage scored
```

For a fast configuration workflow, generate suggestions only:

```bash
python run_eda.py \
  --input data/raw/gl_sample.csv \
  --stage raw \
  --suggest-only \
  --output outputs/eda_suggestions.csv \
  --config-output outputs/suggested_config_patch.json
```

The config patch is intentionally conservative. It only proposes candidate `custom_combos` and `extra_raw_cols`; it labels built-in features such as `supplier_gl_rarity` as already covered instead of asking you to duplicate them.

In `featured` stage, the model has not produced a final `risk_band` yet. The EDA report creates a deterministic review proxy using rule breaches and duplicate flags:

```text
RuleHigh    duplicate candidate or 3+ rule breaches
RuleMedium  1-2 rule breaches
RuleLow     no deterministic review signal
```

The profile includes a `profile_source` field so this proxy is not confused with the final scored risk band.

## Input columns

The cleaner can accept common ERP aliases, but the canonical columns are:

```text
journal_id, journal_line_id, posting_date, posting_time, period,
account_code, account_name, account_type, normal_balance,
cost_centre, task_code, supplier_id, supplier_name,
invoice_number, invoice_date, description, amount, debit_credit,
je_type, prepared_by, approved_by, source_system
```

Missing columns are filled with safe defaults so the pipeline can still run on partial extracts. If `debit_credit` is missing, configure `amount_sign_convention`; provide a chart of accounts mapping when using `normal_balance_positive` or when you want account-type controls and richer explanations.

## Client config

Copy and edit the sample config:

```bash
cp config/sample_config.json config/client_demo.json
python main.py --config config/client_demo.json --input data/raw/gl_sample.csv
```

You can configure:

- client column mappings
- approval limits
- IsolationForest contamination rate
- large amount threshold
- custom categorical rarity combinations
- extra raw categorical columns to frequency encode
- chart of accounts mapping path
- amount sign convention
- debit-credit balance tolerance
- journal pair dictionary path
- rare pair threshold

## Output workbook

The Excel workbook includes:

- `High Risk`
- `Medium Risk`
- `All Results`
- `Duplicates`
- `Disposition Tracker`

The disposition tracker is intended to capture reviewer outcomes such as TP/FP/Resolved/Escalated. Those labels can later be used to calibrate thresholds or train a supervised re-ranker.

## Risk banding

Bands are produced by `assign_risk_band` in `src/reporting/export_report.py`. The blended `risk_score` combines the ML anomaly percentile, deterministic rules weighted by signal strength (`STRONG_RULES` vs `WEAK_RULES`), journal-structure controls, and the dedupe engine's graded `duplicate_risk_level`.

Two design choices keep the High band precise and proportionate:

- **Data-quality flags do not affect the band.** Incomplete COA mapping, unknown posting direction, and missing cost-centre/task are reported separately in `data_quality_issue_count` / `data_quality_flags`, so imperfect reference data does not inflate risk.
- **Escalation is proportionate.** Only high-level duplicates, confirmed high-risk GL pairs, and batch imbalances with *complete* mapping hard-escalate to High; medium duplicates reach at least Medium; low duplicates contribute without forcing High.

All weights and thresholds are module-level constants (`RISK_WEIGHTS`, `MEDIUM_THRESHOLD`, `HIGH_THRESHOLD`) so they can be tuned per client and, in future, calibrated against reviewer disposition outcomes. See `tests/test_risk_calibration.py` for the calibration harness.

## Important limitations

This is not a fraud-proofing system. It is a review prioritisation engine.

- IsolationForest is unsupervised; it does not prove fraud.
- The risk score weights are heuristic and should be calibrated with reviewer outcomes.
- Batch balance and accounting equation checks depend on reliable account mapping and sign convention settings.
- Benford is population-level evidence, not line-level proof.
- The default sample data is synthetic and only for demonstrating workflow.

## Suggested next roadmap

1. Persist model/scaler/encoder artifacts for repeatable monthly scoring.
2. Add reviewer feedback import and supervised re-ranking.
3. Export journal-pair dictionary candidates for reviewer approval.
4. Convert scored-stage EDA findings into reason-code calibration reports.
5. Add SHAP-style or surrogate-model explanations for ML-only anomalies.
6. Add Streamlit dashboard or Power BI export tables.
7. Add database-backed batch runs for warehouse extracts.
