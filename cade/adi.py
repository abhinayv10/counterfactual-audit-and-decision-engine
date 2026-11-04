"""Assumption Deviation Index and Decision Engine (report sections 4.7 and 4.8)."""

import numpy as np
import pandas as pd

WEIGHTS = {
    "magnitude": 0.40,
    "inconsistency": 0.30,
    "low_sample": 0.20,
    "bias": 0.10,
}
SAMPLE_REFERENCE = 30  # promo days at which sample confidence is treated as full
MIN_SAMPLE = 10  # below this a store is flagged and gets provisional guidance


CLIP_QUANTILES = (0.05, 0.95)


def _minmax(series):
    """Min-max to [0, 1] after clipping at the 5th and 95th percentile.

    Without clipping, a few extreme stores stretch the range and push every other
    store toward the same score.
    """
    low, high = series.quantile(CLIP_QUANTILES[0]), series.quantile(CLIP_QUANTILES[1])
    clipped = series.clip(low, high)
    span = high - low
    return (clipped - low) / span if span > 0 else series * 0.0


def tier(adi):
    return "Reliable" if adi > 70 else "Mixed" if adi > 40 else "Unreliable"


def compute_adi(audit, test_only=True):
    """One row per store. Every input is oriented so that higher means less reliable.

    The weighted sum is a vulnerability score, and ADI = 100 - 100 * score, so a high
    ADI means reliable. Consistency and sample size are inverted before weighting
    (inconsistency = spread of deviations, low_sample = 1 - confidence).

    By default only test-period rows are used, because the model was trained on the
    earlier rows and in-sample deviations would be flattered.
    """
    rows = audit[audit["deviation_rel"].notna()]
    if test_only:
        rows = rows[rows["is_test"]]
    grouped = rows.groupby("Store")["deviation_rel"]
    mean_abs = grouped.apply(lambda s: s.abs().mean())
    stats = pd.DataFrame(
        {
            "n_promo_days": grouped.size(),
            "mean_deviation_rel": grouped.mean(),
            "magnitude": mean_abs,
            "inconsistency": grouped.std().fillna(0.0),
        }
    )
    stats["low_sample"] = 1 - (stats["n_promo_days"] / SAMPLE_REFERENCE).clip(upper=1)
    # 1 when every deviation has the same sign (systematic bias), 0 when they cancel.
    stats["bias"] = (stats["mean_deviation_rel"].abs() / mean_abs).fillna(0.0)

    score = sum(w * _minmax(stats[name]) for name, w in WEIGHTS.items())
    stats["adi"] = 100 * (1 - score)
    stats["tier"] = stats["adi"].map(tier)
    stats["low_sample_flag"] = stats["n_promo_days"] < MIN_SAMPLE
    stats["direction"] = np.where(stats["mean_deviation_rel"] < 0, "negative", "positive")
    return stats.reset_index()


def score_breakdown(adi_table):
    """ADI points each input costs a store. A store's ADI is 100 minus the row's sum."""
    return pd.DataFrame(
        {name: 100 * w * _minmax(adi_table[name]) for name, w in WEIGHTS.items()}
    )


def guidance(row):
    """Rule-based message for one store row from `compute_adi`."""
    if row["low_sample_flag"]:
        return (
            "Insufficient promotional history to draw a firm conclusion; "
            "treat guidance as provisional pending more data."
        )
    if row["tier"] == "Reliable":
        return (
            "Promotional effect at this store is well-modelled and consistent; "
            "current promotional cadence can be treated as a dependable planning input."
        )
    if row["tier"] == "Unreliable" and row["direction"] == "negative":
        return (
            "Promotions at this store are underperforming their modelled expectation; "
            "review discount depth or timing before the next cycle."
        )
    if row["tier"] == "Unreliable":
        return (
            "Promotions at this store are outperforming their modelled expectation "
            "unpredictably; check for other sales drivers before relying on the model."
        )
    return (
        "Promotional results at this store are mixed; "
        "monitor the next cycles before changing promotional cadence."
    )


def decide(adi_table):
    out = adi_table.copy()
    out["guidance"] = out.apply(guidance, axis=1)
    return out
