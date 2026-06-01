"""
supplier_profile.py
-------------------
Per-supplier amount distribution profiling.

Why this matters
----------------
Standard z-score (cohort_stats.py) groups by GL account × cost centre.
That's good for detecting unusual amounts within an account.
But it misses a different kind of anomaly:

  "This supplier almost always invoices $2,490 or $3,150.
   Today they invoiced $8,000. That's never happened before."

The GL account might be perfectly normal. The amount might be within
the account's cohort range. But for THIS supplier, it's suspicious.
You need supplier-level distribution profiling to catch it.

Three archetypes, three detection methods
-----------------------------------------

1. Fixed-price suppliers  (e.g. cleaners, security guards, retainers)
   Amounts cluster around a few discrete values.
   Detection: does the new amount match any known cluster?
   Method: cluster-match with 2% tolerance.

2. Narrow-range continuous suppliers  (e.g. IT consultants, lawyers)
   Amounts are continuous but within a band — not a few fixed points.
   Detection: is the new amount in a low-density region of history?
   Method: Kernel Density Estimation (KDE) in log space.

3. Wide-range / sparse suppliers
   Amounts span orders of magnitude, or there's not enough history.
   Detection: fall back to log-space MAD z-score (same as cohort_stats).

KDE explained simply
--------------------
Imagine plotting a histogram of a supplier's historical invoice amounts.
Instead of fixed bins, KDE places a small Gaussian "hill" centred on
every observed data point, then sums all hills into one smooth curve.

The curve tells you: at any given amount, how "dense" is the history?
Dense region = this amount is normal for this supplier.
Sparse region = this amount is unusual → flag it.

We work in log(amount) space because invoice amounts are right-skewed.
Logging compresses the tail and makes the distribution more symmetric,
which gives KDE more reliable estimates.

To score a new invoice:
  logpdf = kde.logpdf(log(new_amount))
  logpdf close to 0  → sits on the density peak → normal
  logpdf very negative → sits in a valley → unusual → flag

Default threshold: logpdf < -6.0 (roughly the 0.2% tail).
Tune this per client; conservative clients may want -4.0.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from scipy.stats import gaussian_kde


# ── Thresholds (tune per client) ──────────────────────────────────────────────

MIN_OBS_KDE        = 30      # need at least this many points for reliable KDE
MIN_OBS_CLUSTER    = 10      # minimum for cluster-match method
FIXED_PRICE_RATIO  = 0.25    # if unique_amounts / total < this → fixed-price
CLUSTER_TOLERANCE  = 0.02    # 2% — new amount must be within 2% of cluster centre
KDE_THRESHOLD      = -6.0    # logpdf below this → anomalous
ZSCORE_HIGH        = 4.0
ZSCORE_MED         = 2.5
EPS                = 1e-9
MAD_SCALE          = 1.4826


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class SupplierProfile:
    supplier_id:     str
    archetype:       str      # 'fixed_price' | 'narrow_range' | 'wide_range' | 'sparse'
    n_obs:           int
    cluster_centres: list     = field(default_factory=list)
    kde:             object   = None
    kde_threshold:   float    = KDE_THRESHOLD
    log_median:      float    = 0.0
    log_mad:         float    = 1.0


# ── Profiler ──────────────────────────────────────────────────────────────────

class SupplierProfiler:
    """
    Builds a per-supplier amount distribution profile and scores new lines.

    Usage
    -----
        sp = SupplierProfiler()
        sp.fit(historical_df)
        scored_df = sp.score(new_df)
    """

    def __init__(
        self,
        kde_threshold:     float = KDE_THRESHOLD,
        cluster_tolerance: float = CLUSTER_TOLERANCE,
    ):
        self.kde_threshold     = kde_threshold
        self.cluster_tolerance = cluster_tolerance
        self._profiles: dict[str, SupplierProfile] = {}

    # ── Fit ───────────────────────────────────────────────────────────────────

    def fit(self, df: pd.DataFrame) -> "SupplierProfiler":
        """Build a profile for every supplier in the training data."""
        pos = df[df["amount_abs"] > 0].copy()
        for sid, grp in pos.groupby("supplier_id"):
            amounts = grp["amount_abs"].dropna().values
            self._profiles[sid] = self._build_profile(sid, amounts)
        return self

    def _build_profile(self, sid: str, amounts: np.ndarray) -> SupplierProfile:
        n = len(amounts)

        if n < MIN_OBS_CLUSTER:
            log_a  = np.log(amounts + EPS)
            median = float(np.median(log_a))
            mad    = float(np.median(np.abs(log_a - median)) * MAD_SCALE) or EPS
            return SupplierProfile(
                supplier_id=sid, archetype="sparse", n_obs=n,
                log_median=median, log_mad=mad,
            )

        # Detect archetype: round to nearest $10, count effective unique prices
        rounded  = np.round(amounts / 10) * 10
        n_unique = len(np.unique(rounded))
        ratio    = n_unique / n

        if ratio < FIXED_PRICE_RATIO:
            return self._build_fixed_price(sid, amounts, rounded)

        if n >= MIN_OBS_KDE:
            return self._build_kde(sid, amounts)

        # Narrow range but not enough for KDE → z-score fallback
        log_a  = np.log(amounts + EPS)
        median = float(np.median(log_a))
        mad    = float(np.median(np.abs(log_a - median)) * MAD_SCALE) or EPS
        return SupplierProfile(
            supplier_id=sid, archetype="wide_range", n_obs=n,
            log_median=median, log_mad=mad,
        )

    def _build_fixed_price(
        self, sid: str, amounts: np.ndarray, rounded: np.ndarray
    ) -> SupplierProfile:
        centres = [
            float(np.median(amounts[rounded == b]))
            for b in np.unique(rounded)
        ]
        return SupplierProfile(
            supplier_id=sid, archetype="fixed_price",
            n_obs=len(amounts), cluster_centres=centres,
        )

    def _build_kde(self, sid: str, amounts: np.ndarray) -> SupplierProfile:
        """
        Fit a Gaussian KDE in log space.

        Bandwidth chosen by Silverman's rule (scipy default):
            bw = 0.9 × min(std, IQR/1.34) × n^(-1/5)

        This works well for unimodal and mildly multimodal distributions.
        For strongly multimodal suppliers, consider bw_method=0.5 to
        preserve peak separation — tune per client.
        """
        log_amounts = np.log(amounts + EPS)
        kde = gaussian_kde(log_amounts)
        return SupplierProfile(
            supplier_id=sid, archetype="narrow_range",
            n_obs=len(amounts), kde=kde,
            kde_threshold=self.kde_threshold,
        )

    # ── Score ─────────────────────────────────────────────────────────────────

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Score each row against its supplier's profile.

        Adds columns:
          supplier_archetype        : which detection method was used
          supplier_anomaly_score    : raw score (logpdf / z / deviation%)
          supplier_anomaly_flag     : bool
          supplier_anomaly_detail   : human-readable explanation
        """
        archetypes, scores, flags, details = [], [], [], []

        for _, row in df.iterrows():
            if row.get("amount_abs", 0) <= 0:
                archetypes.append("unknown"); scores.append(0.0)
                flags.append(False); details.append("")
                continue

            profile = self._profiles.get(row.get("supplier_id", ""))
            if profile is None:
                archetypes.append("unknown"); scores.append(0.0)
                flags.append(False); details.append("")
                continue

            result = self._score_row(row, profile)
            archetypes.append(profile.archetype)
            if result:
                scores.append(result["score"])
                flags.append(True)
                details.append(result["detail"])
            else:
                scores.append(0.0); flags.append(False); details.append("")

        out = df.copy()
        out["supplier_archetype"]      = archetypes
        out["supplier_anomaly_score"]  = scores
        out["supplier_anomaly_flag"]   = flags
        out["supplier_anomaly_detail"] = details
        return out

    def _score_row(self, row, profile: SupplierProfile) -> dict | None:
        if profile.archetype == "fixed_price":
            return self._score_fixed_price(row, profile)
        elif profile.archetype == "narrow_range":
            return self._score_kde(row, profile)
        else:
            return self._score_zscore(row, profile)

    def _score_fixed_price(self, row, profile: SupplierProfile) -> dict | None:
        amt     = row["amount_abs"]
        closest = min(profile.cluster_centres, key=lambda c: abs(c - amt))
        dev     = abs(amt - closest) / max(closest, EPS)

        if dev > self.cluster_tolerance:
            return {
                "score":  round(dev * 100, 2),
                "detail": (
                    f"Amount ${amt:,.0f} deviates {dev*100:.1f}% from nearest "
                    f"historical cluster (${closest:,.0f}). "
                    f"Supplier has {len(profile.cluster_centres)} known price points."
                ),
            }
        return None

    def _score_kde(self, row, profile: SupplierProfile) -> dict | None:
        """
        Evaluate log-probability density at log(amount).

        logpdf interpretation:
          ~0.0   → on the density peak   → very normal
          ~-3.0  → moderate tail         → worth noting
          ~-6.0  → very sparse region    → flag (default threshold)
          <-8.0  → extreme outlier
        """
        log_amt = np.log(row["amount_abs"] + EPS)
        logpdf  = float(profile.kde.logpdf(log_amt)[0])

        if logpdf < profile.kde_threshold:
            return {
                "score":  round(logpdf, 3),
                "detail": (
                    f"Amount ${row['amount_abs']:,.0f} falls in a low-density region "
                    f"of this supplier's historical distribution "
                    f"(log-density {logpdf:.2f}, threshold {profile.kde_threshold:.1f}, "
                    f"n={profile.n_obs} historical transactions)."
                ),
            }
        return None

    def _score_zscore(self, row, profile: SupplierProfile) -> dict | None:
        log_amt = np.log(row["amount_abs"] + EPS)
        z = (log_amt - profile.log_median) / max(profile.log_mad, EPS)

        if abs(z) > ZSCORE_MED:
            return {
                "score":  round(float(z), 3),
                "detail": (
                    f"Amount ${row['amount_abs']:,.0f} is {abs(z):.1f}σ from this "
                    f"supplier's historical median "
                    f"(archetype={profile.archetype}, n={profile.n_obs})."
                ),
            }
        return None

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def profile_summary(self) -> pd.DataFrame:
        return pd.DataFrame([
            {
                "supplier_id": s,
                "archetype":   p.archetype,
                "n_obs":       p.n_obs,
                "n_clusters":  len(p.cluster_centres) if p.cluster_centres else None,
                "has_kde":     p.kde is not None,
            }
            for s, p in self._profiles.items()
        ]).sort_values("archetype")
