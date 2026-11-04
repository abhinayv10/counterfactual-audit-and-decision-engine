"""Counterfactual audit by flipping the Promo feature (report section 4.6)."""

import pandas as pd

from cade.features import feature_matrix

BASELINE_WINDOW = "28D"


def supported_flips(df):
    """(day_of_week, Promo) pairs seen in training dates.

    A flip to a pair the model never trained on (for example a weekend promo, if
    promos only run on weekdays) is an extrapolation, so it is marked unsupported.
    """
    train = df.loc[~df["is_test"]]
    return set(zip(train["day_of_week"], train["Promo"]))


def nonpromo_baseline(df, window=BASELINE_WINDOW):
    """Mean capped sales on a store's non-promo days in the prior window, excluding today.

    Using only non-promo days keeps earlier promotions out of the reference level.
    It does not adjust for weekday mix, which is a known limitation.
    """
    nonpromo = df.assign(nonpromo_sales=df["SalesCapped"].where(df["Promo"] == 0))
    history = nonpromo.set_index("Date").groupby("Store")
    return history["nonpromo_sales"].rolling(window, closed="left").mean().to_numpy()


def run_audit(model, df):
    """Return one row per store-day with both predictions and the deviation.

    `df` must be sorted by Store and Date (as `add_features` returns it).
    `modelled_effect` is predicted sales with Promo=1 minus with Promo=0.
    Deviation is only defined on promo days, where the observed lift over the
    non-promo baseline can be compared with the modelled effect.
    """
    X = feature_matrix(df)
    promo_on, promo_off = X.copy(), X.copy()
    promo_on["Promo"], promo_off["Promo"] = 1, 0
    pred_on, pred_off = model.predict(promo_on), model.predict(promo_off)

    audit = df[["Store", "Date", "Promo", "is_test", "Sales", "SalesCapped"]].copy()
    audit["pred_actual"] = model.predict(X)
    audit["pred_counterfactual"] = pd.Series(
        [off if p == 1 else on for p, on, off in zip(df["Promo"], pred_on, pred_off)],
        index=df.index,
    )
    audit["modelled_effect"] = pred_on - pred_off
    flipped = (df["day_of_week"].to_numpy(), 1 - df["Promo"].to_numpy())
    support = supported_flips(df)
    audit["flip_supported"] = [(d, p) in support for d, p in zip(*flipped)]

    audit["baseline"] = nonpromo_baseline(df)
    audit["observed_lift"] = audit["SalesCapped"] - audit["baseline"]
    audit["deviation"] = audit["observed_lift"] - audit["modelled_effect"]
    undefined = (audit["Promo"] != 1) | audit["baseline"].isna()
    audit.loc[undefined, ["observed_lift", "deviation"]] = float("nan")
    audit["deviation_rel"] = audit["deviation"] / audit["baseline"]
    return audit
