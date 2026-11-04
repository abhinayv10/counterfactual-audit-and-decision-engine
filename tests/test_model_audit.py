import numpy as np
import pandas as pd
import pytest

from cade.adi import MIN_SAMPLE, compute_adi, decide
from cade.audit import nonpromo_baseline, run_audit
from cade.data import build_dataset
from cade.features import add_features
from cade.model import train_models

TRUE_LIFT = 300.0
SMALL_GRID = {"n_estimators": [60], "max_depth": [3], "learning_rate": [0.1]}


def synthetic(n_stores=6, n_days=240, seed=0):
    """Weekday-only promos (Mon-Fri, alternating weeks) with a known +300 lift."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2015-01-05", periods=n_days)
    frames = []
    for store in range(1, n_stores + 1):
        promo = ((dates.day_of_week < 5) & ((dates.isocalendar().week.to_numpy() % 2) == 0)).astype(int)
        sales = 1000 + 50 * store + TRUE_LIFT * promo + rng.normal(0, 20, n_days)
        frames.append(
            pd.DataFrame(
                {
                    "Store": store, "Date": dates, "Sales": sales, "Open": 1,
                    "Promo": promo, "SchoolHoliday": 0, "StateHoliday": "0",
                }
            )
        )
    store_df = pd.DataFrame(
        {
            "Store": range(1, n_stores + 1),
            "StoreType": "a",
            "Assortment": "a",
            "CompetitionDistance": 500.0,
            "CompetitionOpenSinceMonth": 1.0,
            "CompetitionOpenSinceYear": 2014.0,
            "Promo2SinceWeek": np.nan,
            "Promo2SinceYear": np.nan,
            "PromoInterval": np.nan,
        }
    )
    return add_features(build_dataset(pd.concat(frames), store_df))


@pytest.fixture(scope="module")
def fitted():
    df = synthetic()
    return df, train_models(df, grid=SMALL_GRID)


def test_train_models_reports_metrics_for_both_models(fitted):
    _, result = fitted
    assert set(result["metrics"].index) == {"xgboost", "linear_baseline"}
    assert result["metrics"].loc["xgboost", "MAPE"] < 0.15


def test_audit_recovers_known_promo_effect(fitted):
    df, result = fitted
    audit = run_audit(result["xgboost"], df)
    weekday = df["day_of_week"] < 5
    assert audit.loc[weekday, "modelled_effect"].mean() == pytest.approx(TRUE_LIFT, rel=0.2)


def test_audit_marks_weekend_promo_flip_as_unsupported(fitted):
    df, result = fitted
    audit = run_audit(result["xgboost"], df)
    weekend_nonpromo = (df["day_of_week"] >= 5) & (df["Promo"] == 0)
    assert not audit.loc[weekend_nonpromo, "flip_supported"].any()
    weekday_nonpromo = (df["day_of_week"] < 5) & (df["Promo"] == 0)
    assert audit.loc[weekday_nonpromo, "flip_supported"].all()


def test_deviation_is_only_defined_on_promo_days(fitted):
    df, result = fitted
    audit = run_audit(result["xgboost"], df)
    assert audit.loc[audit["Promo"] == 0, "deviation"].isna().all()
    assert audit.loc[audit["Promo"] == 1, "deviation"].notna().any()


def test_baseline_uses_only_nonpromo_days_and_excludes_today():
    df = synthetic(n_stores=1, n_days=30)
    base = nonpromo_baseline(df)
    first_promo_day = df.index[(df["Promo"] == 1) & (df.index > 14)][0]
    prior = df.loc[: first_promo_day - 1]
    prior = prior[prior["Promo"] == 0]
    window = prior[prior["Date"] >= df.loc[first_promo_day, "Date"] - pd.Timedelta(days=28)]
    assert base[first_promo_day] == pytest.approx(window["SalesCapped"].mean())


def make_audit(deviations_by_store, is_test=True):
    rows = [
        {"Store": s, "deviation_rel": d, "is_test": is_test}
        for s, devs in deviations_by_store.items()
        for d in devs
    ]
    return pd.DataFrame(rows)


def test_adi_orientation_consistent_small_deviation_beats_erratic_large():
    rng = np.random.default_rng(1)
    audit = make_audit(
        {
            1: rng.normal(0.0, 0.01, 40),  # accurate and consistent
            2: rng.normal(0.0, 0.5, 40),  # erratic
            3: rng.normal(-0.4, 0.05, 40),  # biased
        }
    )
    adi = compute_adi(audit).set_index("Store")["adi"]
    assert adi[1] > adi[2]
    assert adi[1] > adi[3]
    assert adi.between(0, 100).all()


def test_adi_more_sample_data_raises_adi_and_few_samples_are_flagged():
    rng = np.random.default_rng(2)
    devs = rng.normal(0.0, 0.1, 40)
    audit = make_audit({1: devs, 2: devs[:5], 3: devs})
    table = compute_adi(audit).set_index("Store")
    assert table.loc[1, "adi"] > table.loc[2, "adi"]
    assert table.loc[2, "n_promo_days"] < MIN_SAMPLE
    assert table.loc[2, "low_sample_flag"]


def test_decision_engine_gives_provisional_guidance_for_low_sample():
    audit = make_audit({1: np.linspace(-0.1, 0.1, 40), 2: [0.05, -0.05, 0.02]})
    decided = decide(compute_adi(audit)).set_index("Store")
    assert "provisional" in decided.loc[2, "guidance"]
    assert "provisional" not in decided.loc[1, "guidance"]


def test_adi_test_only_ignores_training_period_rows():
    audit = pd.concat(
        [make_audit({1: [5.0] * 30}, is_test=False), make_audit({1: [0.01] * 30})]
    )
    assert compute_adi(audit, test_only=True).loc[0, "mean_deviation_rel"] == pytest.approx(0.01)
