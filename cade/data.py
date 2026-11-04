"""Load, clean and split the Rossmann data (report section 4.3)."""

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TEST_FRACTION = 0.2
CAP_QUANTILE = 0.99


def load_raw(raw_dir=RAW_DIR):
    # StateHoliday mixes 0 and "0" in the source file, so read it as text.
    train = pd.read_csv(
        Path(raw_dir) / "train.csv",
        parse_dates=["Date"],
        dtype={"StateHoliday": str},
    )
    store = pd.read_csv(Path(raw_dir) / "store.csv")
    return train, store


def clean_sales(train):
    # Zero-sale open days are dropped as well as closed days: MAPE is undefined on them.
    keep = (train["Open"] == 1) & train["Sales"].notna() & (train["Sales"] > 0)
    return train[keep].sort_values(["Store", "Date"]).reset_index(drop=True)


def clean_stores(store):
    store = store.copy()
    store["CompetitionDistance"] = store["CompetitionDistance"].fillna(
        store["CompetitionDistance"].median()
    )
    store["PromoInterval"] = store["PromoInterval"].astype(object).fillna("none")
    store[["Promo2SinceWeek", "Promo2SinceYear"]] = store[
        ["Promo2SinceWeek", "Promo2SinceYear"]
    ].fillna(0)
    return store


def first_test_date(dates, test_fraction=TEST_FRACTION):
    unique_dates = np.sort(pd.Series(dates).unique())
    return unique_dates[int(len(unique_dates) * (1 - test_fraction))]


def build_dataset(train, store, test_fraction=TEST_FRACTION, cap_quantile=CAP_QUANTILE):
    """Return the merged data with `is_test` and `SalesCapped` columns.

    The cap is fitted on training dates only, so test outliers cannot affect it.
    `Sales` stays uncapped so that evaluation can use the real values.
    """
    df = clean_sales(train).merge(clean_stores(store), on="Store", how="left")
    df["is_test"] = df["Date"] >= first_test_date(df["Date"], test_fraction)
    cap = df.loc[~df["is_test"], "Sales"].quantile(cap_quantile)
    df["SalesCapped"] = df["Sales"].clip(upper=cap)
    return df
