"""Plain-language summaries of the audit, used by the dashboard and the query layer.

Store-level and chain-level figures use test-period promo days only, the same rows
the ADI uses, because the model never saw them during training.
"""

import numpy as np
import pandas as pd

AS_EXPECTED_BAND = 0.10  # a gap within +/-10% of the expected lift reads as "as expected"


def lift_gap(rows):
    """Mean actual lift, mean expected lift and the gap between them as a fraction.

    The gap is NaN when the expected lift is not positive, since a percentage of it
    would mean nothing.
    """
    actual, expected = rows["observed_lift"].mean(), rows["modelled_effect"].mean()
    gap = (actual - expected) / expected if expected > 0 else float("nan")
    return {"actual": actual, "expected": expected, "gap": gap}


def verdict_phrase(gap):
    if np.isnan(gap):
        return "had no positive expected lift to compare against"
    if abs(gap) <= AS_EXPECTED_BAND:
        return "delivered about what the model expected"
    direction = "more" if gap > 0 else "less"
    return f"delivered {abs(gap):.0%} {direction} than the model expected"


def no_promo_prediction(audit):
    """The model's sales estimate for each day had no promotion run."""
    return np.where(audit["Promo"] == 1, audit["pred_counterfactual"], audit["pred_actual"])


def audited_rows(audit):
    return audit[audit["is_test"] & audit["deviation"].notna()]


def network_summary(audit, adi):
    promo = audit[audit["is_test"] & (audit["Promo"] == 1)]
    test_dates = audit.loc[audit["is_test"], "Date"]
    tiers = adi["tier"].value_counts()
    by_store = audited_rows(audit).groupby("Store")[["observed_lift", "modelled_effect"]].mean()
    store_gap = (by_store["observed_lift"] - by_store["modelled_effect"]) / by_store["modelled_effect"]
    return {
        "stores": len(adi),
        "decisions": int((audit["Promo"] == 1).sum()),
        "test_decisions": len(promo),
        "lift": promo["modelled_effect"].sum() / promo["pred_counterfactual"].sum(),
        "extra_sales": promo["modelled_effect"].sum(),
        "within_band": (store_gap.abs() <= AS_EXPECTED_BAND).mean(),
        "test_start": test_dates.min(),
        "test_end": test_dates.max(),
        "tiers": {name: int(tiers.get(name, 0)) for name in ("Reliable", "Mixed", "Unreliable")},
    }


def weekly_chain(audit):
    """Chain-wide weekly sales against the no-promotion estimate, test period only.

    Partial weeks at either end of the test period are dropped, since they would
    read as sudden falls in sales.
    """
    test = audit[audit["is_test"]].assign(no_promo=lambda d: no_promo_prediction(d))
    weekly = (
        test.set_index("Date")
        .resample("W-SUN")
        .agg(actual=("Sales", "sum"), no_promo=("no_promo", "sum"), days=("Sales", "size"))
    )
    weekly = weekly[weekly["days"] >= 0.8 * weekly["days"].median()]
    return weekly[["actual", "no_promo"]].reset_index()


def store_lifts(audit, adi):
    """One row per store: ADI fields plus expected and actual lift as % of its baseline."""
    grouped = audited_rows(audit).groupby("Store")
    lifts = pd.DataFrame(
        {
            "actual": grouped["observed_lift"].mean(),
            "expected": grouped["modelled_effect"].mean(),
            "baseline": grouped["baseline"].mean(),
        }
    )
    lifts["actual_pct"] = lifts["actual"] / lifts["baseline"]
    lifts["expected_pct"] = lifts["expected"] / lifts["baseline"]
    lifts["gap"] = (lifts["actual"] - lifts["expected"]) / lifts["expected"].where(lifts["expected"] > 0)
    return adi.merge(lifts.reset_index(), on="Store", how="left")
