"""
schema_config.py
----------------
Handles two problems that come up with every real client engagement:

Problem 1 — Column name mismatch
---------------------------------
Client exports "GL Account" instead of "account_code".
Client exports "Vendor" instead of "supplier_name".
Every ERP has different column naming conventions.

Solution: a ColumnMapper that applies client-specific mappings
BEFORE our standard alias list in clean_gl.py.

Priority order (first match wins):
  1. client_map    : provided in config file, highest priority
  2. fuzzy_match   : Levenshtein distance ≤ 2 on lowercased names
  3. standard aliases : the existing _COLUMN_ALIASES dict in clean_gl.py

Problem 2 — User-specified column combinations
-----------------------------------------------
The RarityEncoder has 4 hardcoded combos:
  supplier × GL, supplier × CC, GL × CC, user × amount_band

A client might know that in their business,
  project_manager × account_code × cost_centre
is the most meaningful combination to watch.

Solution: a FeatureConfig that reads custom_combos from the JSON config
and passes them to a CustomCombosEncoder at runtime.

Config file format (JSON)
--------------------------
{
  "column_map": {
    "GL Account":        "account_code",
    "Cost Center":       "cost_centre",
    "Vendor":            "supplier_name",
    "Vendor ID":         "supplier_id",
    "Invoice #":         "invoice_number",
    "Posted By":         "prepared_by",
    "Approved By":       "approved_by",
    "Transaction Date":  "posting_date",
    "Journal":           "journal_id",
    "Line":              "journal_line_id",
    "Debit/Credit":      "debit_credit",
    "Type":              "je_type",
    "Source":            "source_system"
  },

  "custom_combos": [
    ["prepared_by", "account_code"],
    ["je_type", "account_code", "cost_centre"],
    ["supplier_id", "account_code", "cost_centre", "je_type"]
  ],

  "extra_raw_cols": [
    "account_code",
    "cost_centre",
    "je_type"
  ],

  "approval_limits": [2500, 5000, 10000, 25000, 50000, 100000],
  "contamination": 0.03,
  "large_amount": 100000
}
"""

import json
import logging
from pathlib import Path
from dataclasses import dataclass, field

import pandas as pd

log = logging.getLogger("anor.config")

try:
    from rapidfuzz.distance import Levenshtein
    _HAS_RAPIDFUZZ = True
except ImportError:
    _HAS_RAPIDFUZZ = False


# ── Default pipeline config (used when no JSON is provided) ───────────────────

@dataclass
class PipelineConfig:
    """All tunable parameters for one client engagement."""

    # Column mapping: client column name → our standard name
    column_map: dict = field(default_factory=dict)

    # User-specified column combinations for rarity encoding
    # Each element is a list of column names to group together
    custom_combos: list[list[str]] = field(default_factory=list)

    # Raw categorical columns to frequency-encode and feed directly to iForest
    # These complement the engineered rarity features
    extra_raw_cols: list[str] = field(default_factory=list)

    # Detection tuning
    approval_limits: list[float] = field(
        default_factory=lambda: [2_500, 5_000, 10_000, 25_000, 50_000, 100_000]
    )
    contamination: float = 0.03
    large_amount: float = 100_000

    # Accounting-aware controls
    # Default sign convention is debit_positive — the most common enterprise
    # GL export format and the only one that works without a chart of accounts.
    # Switch to normal_balance_positive once a client COA is supplied.
    account_mapping_path: str = "config/chart_of_accounts_sample.csv"
    amount_sign_convention: str = "debit_positive"
    balance_tolerance: float = 0.01
    journal_pair_dictionary_path: str = "config/journal_pair_categories_sample.csv"
    rare_pair_threshold: float = 0.98

    @classmethod
    def from_json(cls, path: str) -> "PipelineConfig":
        """Load config from a JSON file."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            column_map     = data.get("column_map",     {}),
            custom_combos  = data.get("custom_combos",  []),
            extra_raw_cols = data.get("extra_raw_cols", []),
            approval_limits= data.get("approval_limits",
                                      [2_500, 5_000, 10_000, 25_000, 50_000, 100_000]),
            contamination  = data.get("contamination",  0.03),
            large_amount   = data.get("large_amount",   100_000),
            account_mapping_path = data.get("account_mapping_path", "config/chart_of_accounts_sample.csv"),
            amount_sign_convention = data.get("amount_sign_convention", "debit_positive"),
            balance_tolerance = data.get("balance_tolerance", 0.01),
            journal_pair_dictionary_path = data.get("journal_pair_dictionary_path", "config/journal_pair_categories_sample.csv"),
            rare_pair_threshold = data.get("rare_pair_threshold", 0.98),
        )

    def to_json(self, path: str) -> None:
        """Save config to a JSON file (useful for generating a template)."""
        Path(path).write_text(
            json.dumps(self.__dict__, indent=2),
            encoding="utf-8"
        )
        log.info("Config saved to %s", path)


# ── Column mapper ─────────────────────────────────────────────────────────────

class ColumnMapper:
    """
    Maps client column names to our standard names.

    Three-layer resolution:
      1. client_map  (from config file — highest priority)
      2. fuzzy match (Levenshtein ≤ 2 on lowercased, stripped names)
      3. Falls through to clean_gl.py's standard alias list

    Usage
    -----
        mapper = ColumnMapper(config.column_map)
        df = mapper.apply(df)
        mapper.report()   # see what was mapped / what's still missing
    """

    # Our canonical column names that the pipeline needs
    STANDARD_COLS = {
        "journal_id", "journal_line_id", "posting_date", "posting_time",
        "period", "account_code", "account_name", "cost_centre", "task_code",
        "supplier_id", "supplier_name", "invoice_number", "invoice_date",
        "description", "amount", "debit_credit", "je_type",
        "prepared_by", "approved_by", "source_system",
        "account_type", "normal_balance",
    }

    def __init__(self, client_map: dict[str, str] = None):
        self._client_map  = {k.strip(): v for k, v in (client_map or {}).items()}
        self._applied     = {}   # what was actually renamed
        self._unresolved  = []   # standard cols still missing after mapping

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply client_map then fuzzy matching to df columns."""
        df = df.copy()
        self._applied    = {}
        self._unresolved = []

        # Step 1: client_map (exact, case-insensitive)
        rename = {}
        for col in df.columns:
            for client_name, std_name in self._client_map.items():
                if col.strip().lower() == client_name.strip().lower():
                    if std_name not in df.columns:
                        rename[col] = std_name
                        break

        if rename:
            df = df.rename(columns=rename)
            self._applied.update(rename)
            log.info("  ColumnMapper: %d columns mapped via client config", len(rename))

        # Step 2: fuzzy match remaining standard columns
        if _HAS_RAPIDFUZZ:
            df = self._fuzzy_match(df)

        # Step 3: report what's still missing
        missing = self.STANDARD_COLS - set(df.columns)
        if missing:
            self._unresolved = sorted(missing)
            log.debug(
                "  ColumnMapper: %d standard columns not found (will use defaults): %s",
                len(missing), missing
            )

        return df

    def _fuzzy_match(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        For each standard column not yet in df, look for a client column
        whose lowercased name is within Levenshtein distance 2.
        Only renames if the match is unambiguous (exactly one candidate).
        """
        already_mapped = set(df.columns)
        rename = {}

        for std_col in self.STANDARD_COLS:
            if std_col in already_mapped:
                continue
            candidates = []
            for client_col in df.columns:
                if client_col in rename.values():
                    continue
                dist = Levenshtein.distance(
                    client_col.lower().replace(" ", "_"),
                    std_col.lower()
                )
                if dist <= 2:
                    candidates.append((dist, client_col))

            if len(candidates) == 1:
                _, client_col = candidates[0]
                rename[client_col] = std_col
                log.info(
                    "  ColumnMapper: fuzzy matched '%s' → '%s'",
                    client_col, std_col
                )

        if rename:
            df = df.rename(columns=rename)
            self._applied.update(rename)

        return df

    def report(self) -> None:
        """Log a summary of what was mapped and what's missing."""
        if self._applied:
            log.info("  Column mappings applied:")
            for src, dst in self._applied.items():
                log.info("    %-30s → %s", src, dst)
        if self._unresolved:
            log.warning(
                "  Standard columns not found in source data "
                "(will be added as empty defaults): %s",
                self._unresolved
            )
