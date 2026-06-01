# Changelog

## v0.9.5 - Fix gitignore root-cause that dropped src/models

- Fixed the `.gitignore` rule `models/` which matched **any** directory named `models` at any depth, silently un-tracking the entire `src/models/` source package (including `score_model.py`). Anchored it to `/models/` so only root-level fitted-model artefacts are ignored while `src/models/` source is tracked. The previous "restore" only replaced the file on disk; this fixes the cause so `git add` / `git archive` / `git clean` can no longer drop the package again.
- Verified all 30 source files under `src/` are tracked by git, with sensitive client data, configs, COA files, outputs and model artefacts still correctly ignored.

## v0.9.4 - Repository hygiene & safe defaults

- Restored the comprehensive `.gitignore` (lost in the v0.9.2/v0.9.3 branch): client GL exports under `data/raw/*.csv|xlsx`, substance-check files (`po_register*`, `grn_log*`, `approved_vendors*`, `budget_tracker*`), `config/client_*.json`, model artefacts, and generated `outputs/*`, while keeping the synthetic `gl_sample.csv` and the sample configs tracked.
- Restored `.dockerignore` so client data is never baked into the image (it is mounted as a runtime volume instead).
- Added client chart-of-accounts and journal-pair dictionaries to the ignore rules (`config/coa_client_*.csv`, `config/chart_of_accounts_client_*.csv`, `config/journal_pair_client_*.csv`) while keeping the sample COA and pair files tracked.
- Changed the default `amount_sign_convention` from `normal_balance_positive` to `debit_positive`. The new default works without a chart of accounts and matches the most common enterprise GL export format; explicit DR/CR columns still take priority. Switch back to `normal_balance_positive` per client once a COA is supplied.
- Restored the missing `src.models.score_model` package so the CLI, EDA scored stage, and calibration tests can import `score_anomalies`.
- Aligned sample/test config and README examples with the new `debit_positive` default.

## v0.9.3 - Risk banding recalibration

- Reworked `assign_risk_band` to weight deterministic rules by signal strength (`STRONG_RULES` vs `WEAK_RULES`) instead of a flat `rule_breach_count * 10`, so a high-prevalence weak signal (e.g. weekend posting) can no longer push clean lines into High on its own.
- Separated data-quality flags (`rule_incomplete_account_mapping`, `rule_unknown_posting_direction`, missing cost-centre/task) out of the risk score; they are now surfaced in new `data_quality_issue_count` and `data_quality_flags` columns and never inflate the band.
- Banding now consumes the dedupe engine's graded `duplicate_risk_level` (high → High, medium → at least Medium, low → contributes without forcing High), instead of escalating every duplicate to High. Falls back to High when no level is present.
- Batch-imbalance now escalates to High only when the journal's account mapping is complete (`batch_mapping_missing_count == 0`), so a sign-convention / COA artifact no longer forces every line of a journal to High.
- Exposed all banding weights and thresholds as module-level constants (`RISK_WEIGHTS`, `MEDIUM_THRESHOLD`, `HIGH_THRESHOLD`) for per-client tuning and future reviewer-disposition calibration.
- Added `tests/test_risk_calibration.py`: planted ground-truth population with precision@High, recall, and proportionality assertions, plus unit guards for the four behaviours above. On the synthetic sample the High band dropped from 26% to 18% with no loss of genuine duplicate/control coverage.

## v0.9.2 - Accounting-aware journal structure intelligence

- Added chart-of-accounts mapping for `account_type` and `normal_balance`.
- Added accounting line standardisation for GL exports with or without `debit_credit` fields.
- Added support for `amount_sign_convention`: `debit_positive`, `credit_positive`, and `normal_balance_positive`.
- Added standard debit/credit amounts and `posting_direction` inference.
- Added journal batch balance controls: debit total, credit total, balance difference, and unbalanced batch rule.
- Added accounting equation movement check using normal-balance movements.
- Added complex journal structure classification: `one_to_one`, `one_to_many`, `many_to_one`, `many_to_many`, and `unknown`.
- Added debit-credit GL pair frequency profiling and rarity features.
- Added journal-pair business dictionary for routine and high-risk posting patterns.
- Added high-risk pair, rare pair, unknown pair, incomplete mapping, and unknown posting-direction rules.
- Added accounting-aware reason codes and risk-score escalation.
- Added synthetic balanced journal sample data with payroll, unbalanced, suspense, and no-DC examples.
- Added regression tests for accounting standardisation, batch balance, and known many-to-many patterns.

## v0.9.1 - Featured-stage risk proxy fix

- Fixed featured-stage EDA `risk_profile` returning empty output before model scoring.
- Added deterministic proxy bands for featured diagnostics: `RuleHigh`, `RuleMedium`, and `RuleLow`.
- Added `profile_source` to distinguish true exported risk bands, ML percentile proxy bands, and deterministic rule proxy bands.
- Added regression tests for featured and scored risk-profile behaviour.

## v0.9 - Stage-aware EDA

- Upgraded `run_eda.py` from a side utility into a three-stage diagnostic workflow: `raw`, `featured`, and `scored`.
- Added raw-stage checks for data quality, missingness, cardinality, numeric skew, and Cramér's V categorical associations.
- Added featured-stage diagnostics after dedupe, engineered features, and deterministic rules.
- Added scored-stage diagnostics after IsolationForest scoring and risk-band assignment.
- Made EDA config-aware: built-in combinations such as supplier × GL are labelled as already covered instead of being recommended again.
- Added conservative config-patch export via `--config-output`, generating candidate `custom_combos` and `extra_raw_cols`.
- Added diagnostic handling for identifier/name pairs such as supplier_id × supplier_name so they are not added as behavioural model features.
- Filtered model output fields from feature suggestions to avoid feedback-loop recommendations.

## v0.8 - Improved merge

- Reordered the pipeline so deterministic rules run after feature engineering.
- Added optional historical baseline support via `--baseline` and score-window support via `--score-from` / `--score-to`.
- Changed exact duplicate detection to use signed `amount` instead of `amount_abs` where possible.
- Updated near-duplicate detection to mark both sides of a pair and expose matched entry IDs.
- Normalised invoice numbers for fuzzy invoice, invoice reuse, and supplier alias detection.
- Fixed supplier alias merge/index bug by preserving original indices.
- Added duplicate traceability fields: `duplicate_strategy`, `duplicate_group_id`, and `duplicate_match_entry_ids`.
- Added `invoice_number_norm` during cleaning.
- Improved mixed ISO/AU date parsing.
- Added Docker, Docker Compose, requirements, README, synthetic sample-data generator, and gitignore.
- Added regression tests for the key dedupe and invoice-normalisation fixes.
