import numpy as np
import pandas as pd
import pytest

from cade.data import build_dataset, clean_sales, clean_stores
from cade.features import add_features, feature_matrix


def make_train(n_days=10, sales=None):
    dates = pd.date_range("2015-01-05", periods=n_days)
    return pd.DataFrame(
        {
            "Store": 1,
            "Date": dates,
            "Sales": sales if sales is not None else [100.0] * n_days,
            "Open": 1,
            "Promo": 1,
            "SchoolHoliday": 0,
            "StateHoliday": "0",
        }
    )


def make_store():
    return pd.DataFrame(
        {
            "Store": [1, 2],
            "StoreType": ["a", "b"],
            "Assortment": ["a", "c"],
            "CompetitionDistance": [100.0, np.nan],
            "CompetitionOpenSinceMonth": [1.0, np.nan],
            "CompetitionOpenSinceYear": [2015.0, np.nan],
            "Promo2SinceWeek": [np.nan, 5.0],
            "Promo2SinceYear": [np.nan, 2014.0],
            "PromoInterval": [np.nan, "Jan,Apr"],
        }
    )


def test_clean_sales_drops_closed_and_zero_sale_days():
    train = make_train(n_days=3, sales=[100.0, 0.0, 100.0])
    train.loc[2, "Open"] = 0
    assert len(clean_sales(train)) == 1


def test_clean_stores_fills_missing_values():
    store = clean_stores(make_store())
    assert store.loc[1, "CompetitionDistance"] == 100.0
    assert store.loc[0, "PromoInterval"] == "none"
    assert store.loc[0, "Promo2SinceYear"] == 0


def test_split_is_by_date_with_test_after_train():
    df = build_dataset(make_train(n_days=10), make_store())
    assert df["is_test"].sum() == 2
    assert df.loc[~df["is_test"], "Date"].max() < df.loc[df["is_test"], "Date"].min()


def test_cap_ignores_test_outliers_and_keeps_raw_sales():
    sales = [100.0] * 9 + [1_000_000.0]
    df = build_dataset(make_train(n_days=10, sales=sales), make_store())
    assert df["SalesCapped"].max() == pytest.approx(100.0)
    assert df["Sales"].max() == 1_000_000.0


def test_rolling_features_exclude_the_current_day():
    sales = [100.0] * 10
    baseline = add_features(build_dataset(make_train(sales=sales), make_store()))
    sales[5] = 50.0
    changed = add_features(build_dataset(make_train(sales=sales), make_store()))
    assert baseline.loc[5, "sales_last_7d_avg"] == changed.loc[5, "sales_last_7d_avg"]
    assert baseline.loc[6, "sales_last_7d_avg"] != changed.loc[6, "sales_last_7d_avg"]


def test_rolling_windows_have_expected_values():
    train = make_train(n_days=10, sales=[float(i) for i in range(1, 11)])
    # cap_quantile=1.0 disables capping, so the window means are exact.
    df = add_features(build_dataset(train, make_store(), cap_quantile=1.0))
    assert np.isnan(df.loc[0, "sales_last_7d_avg"])
    assert df.loc[0, "promo_last_30d_count"] == 0
    assert df.loc[8, "sales_last_7d_avg"] == pytest.approx(np.mean(range(2, 9)))
    assert df.loc[8, "promo_last_30d_count"] == 8


def test_rolling_windows_do_not_cross_stores():
    first, second = make_train(n_days=5), make_train(n_days=5)
    second["Store"] = 2
    df = add_features(build_dataset(pd.concat([first, second]), make_store()))
    assert np.isnan(df.loc[df["Store"] == 2, "sales_last_7d_avg"].iloc[0])


def test_feature_matrix_columns_do_not_depend_on_values_present():
    df = add_features(build_dataset(make_train(), make_store()))
    matrix = feature_matrix(df)
    assert "StoreType_d" in matrix.columns
    assert "StateHoliday_c" in matrix.columns
    assert matrix["StoreType_a"].eq(1).all()
    assert "Customers" not in matrix.columns
    assert len(matrix) == len(df)


def test_store_level_features_ignore_test_period_sales():
    sales = [100.0] * 10
    baseline = add_features(build_dataset(make_train(sales=sales), make_store()))
    sales[9] = 500.0  # a test-period day (the last 2 of 10 dates are test)
    changed = add_features(build_dataset(make_train(sales=sales), make_store()))
    for column in ["store_mean_sales", "store_dow_mean_sales"]:
        assert baseline[column].equals(changed[column])
