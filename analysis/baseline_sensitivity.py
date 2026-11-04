"""How much do the audit's store-level gaps depend on the choice of baseline?

Run after run_pipeline.py, from the project root:
    python analysis/baseline_sensitivity.py

Every deviation splits exactly into two parts:

    deviation = (sales - prediction with promo) + (prediction without promo - baseline)
                 model error                       baseline mismatch

So a store can show a large gap even when the model predicted its sales well. This
script measures that split, then recomputes the share of stores within 10% of their
expected lift under alternative baselines. It changes no pipeline output.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BAND = 0.10


def same_weekday_baseline(audit, window):
    """Mean capped sales on non-promo days of the same weekday, in the prior window."""
    frame = audit.assign(
        dow=audit["Date"].dt.day_of_week,
        nonpromo=audit["SalesCapped"].where(audit["Promo"] == 0),
    )
    rolled = (
        frame.set_index("Date")
        .groupby(["Store", "dow"])["nonpromo"]
        .rolling(window, closed="left")
        .mean()
        .rename("value")
        .reset_index()
    )
    merged = frame.merge(rolled, on=["Store", "dow", "Date"], how="left")
    return merged["value"].to_numpy()


def within_band(actual, expected):
    """Share of stores within the band of their expected lift, and the median gap."""
    by_store = pd.DataFrame({"actual": actual, "expected": expected}).groupby(level=0).mean()
    gap = (by_store["actual"] - by_store["expected"]) / by_store["expected"]
    return (gap.abs() <= BAND).mean(), gap.median()


def main():
    audit = pd.read_csv(ROOT / "data" / "processed" / "audit.csv", parse_dates=["Date"])
    audit = audit.sort_values(["Store", "Date"]).reset_index(drop=True)
    audit["same_day_28"] = same_weekday_baseline(audit, "28D")
    audit["same_day_56"] = same_weekday_baseline(audit, "56D")

    rows = audit[audit["is_test"] & audit["deviation"].notna()].set_index("Store")
    model_error = rows["SalesCapped"] - rows["pred_actual"]
    mismatch = rows["pred_counterfactual"] - rows["baseline"]

    print("Split of the deviation, test-period promo days")
    print(f"  mean |deviation|          {rows['deviation'].abs().mean():>8,.0f}")
    print(f"  mean |model error|        {model_error.abs().mean():>8,.0f}")
    print(f"  mean |baseline mismatch|  {mismatch.abs().mean():>8,.0f}")

    store_deviation = rows["deviation"].groupby(level=0).mean()
    print("Correlation with each store's mean deviation")
    print(f"  model error               {store_deviation.corr(model_error.groupby(level=0).mean()):>8.2f}")
    print(f"  baseline mismatch         {store_deviation.corr(mismatch.groupby(level=0).mean()):>8.2f}")

    scenarios = {
        "Rolling 28-day non-promo (pipeline)": rows["SalesCapped"] - rows["baseline"],
        "Same weekday, prior 28 days": rows["SalesCapped"] - rows["same_day_28"],
        "Same weekday, prior 56 days": rows["SalesCapped"] - rows["same_day_56"],
        "Model's own no-promo estimate": rows["SalesCapped"] - rows["pred_counterfactual"],
    }
    print("Stores within 10% of their expected lift")
    for name, actual in scenarios.items():
        known = actual.notna()
        share, median = within_band(actual[known], rows.loc[known, "modelled_effect"])
        print(f"  {name:<37} {share:>6.1%}   median gap {median:+.1%}")

    size = rows["deviation_rel"].abs().groupby(level=0).mean()
    alternative = (rows["SalesCapped"] - rows["same_day_56"] - rows["modelled_effect"]) / rows["same_day_56"]
    print("Rank correlation of store deviation size, pipeline vs same weekday 56 days")
    print(f"  {size.corr(alternative.abs().groupby(level=0).mean(), method='spearman'):.2f}")


if __name__ == "__main__":
    main()
