"""Engineered features (report section 4.4)."""

import pandas as pd

# Customers is deliberately absent: it is only known after the day ends and is
# itself affected by the promotion, so it would absorb part of the promo effect.
NUMERIC_FEATURES = [
    "Promo",
    "CompetitionDistance",
    "SchoolHoliday",
    "day_of_week",
    "month",
    "is_weekend",
    "sales_last_7d_avg",
    "promo_last_30d_count",
    "competition_open_months",
    "store_mean_sales",
    "store_dow_mean_sales",
]
CATEGORIES = {
    "StoreType": ["a", "b", "c", "d"],
    "Assortment": ["a", "b", "c"],
    "StateHoliday": ["0", "a", "b", "c"],
}


def add_features(df):
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)
    df["day_of_week"] = df["Date"].dt.day_of_week
    df["month"] = df["Date"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # closed="left" excludes the current day, which is the report's one-period shift.
    # Windows are calendar-based, so stores with gaps in their records stay correct.
    history = df.set_index("Date").groupby("Store")
    df["sales_last_7d_avg"] = (
        history["SalesCapped"].rolling("7D", closed="left").mean().to_numpy()
    )
    df["promo_last_30d_count"] = (
        history["Promo"].rolling("30D", closed="left").sum().fillna(0).to_numpy()
    )

    months_open = (df["Date"].dt.year - df["CompetitionOpenSinceYear"]) * 12 + (
        df["Date"].dt.month - df["CompetitionOpenSinceMonth"]
    )
    df["competition_open_months"] = months_open.clip(lower=0)

    # Store-level history from training dates only, so test-period sales cannot leak in.
    # Without it the model cannot tell stores apart beyond type and assortment.
    train = df[~df["is_test"]] if "is_test" in df else df
    store_mean = train.groupby("Store")["SalesCapped"].mean()
    store_dow_mean = train.groupby(["Store", "day_of_week"])["SalesCapped"].mean()
    df["store_mean_sales"] = df["Store"].map(store_mean)
    keys = pd.MultiIndex.from_arrays([df["Store"], df["day_of_week"]])
    df["store_dow_mean_sales"] = store_dow_mean.reindex(keys).to_numpy()
    return df


def feature_matrix(df):
    """One-hot encode with fixed categories, so train and test columns always match."""
    encoded = [df[NUMERIC_FEATURES]]
    for column, categories in CATEGORIES.items():
        values = pd.Categorical(df[column], categories=categories)
        encoded.append(pd.get_dummies(values, prefix=column, dtype=int).set_index(df.index))
    return pd.concat(encoded, axis=1)
