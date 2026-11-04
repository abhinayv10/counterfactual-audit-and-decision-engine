import numpy as np
import pandas as pd
import pytest

from cade.adi import compute_adi, score_breakdown
from cade.query import answer
from cade.summary import (
    lift_gap,
    network_summary,
    no_promo_prediction,
    store_lifts,
    verdict_phrase,
    weekly_chain,
)
from cade.ui import landscape_chart, store_chart


def make_audit():
    """Two stores over four weeks, with a promotion on weekdays of alternate weeks."""
    dates = pd.date_range("2015-01-05", periods=28)
    frames = []
    for store, actual_lift in ((1, 110.0), (2, 200.0)):
        promo = ((dates.day_of_week < 5) & (((dates - dates[0]).days // 7) % 2 == 0)).astype(int)
        base = 1000.0
        frames.append(
            pd.DataFrame(
                {
                    "Store": store,
                    "Date": dates,
                    "Promo": promo,
                    "is_test": True,
                    "Sales": base + actual_lift * promo,
                    "pred_actual": base + 100.0 * promo,
                    "pred_counterfactual": np.where(promo == 1, base, base + 100.0),
                    "modelled_effect": 100.0,
                    "baseline": base,
                    "observed_lift": np.where(promo == 1, actual_lift, np.nan),
                    "deviation": np.where(promo == 1, actual_lift - 100.0, np.nan),
                    "deviation_rel": np.where(promo == 1, (actual_lift - 100.0) / base, np.nan),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def make_adi():
    return pd.DataFrame(
        {
            "Store": [1, 2],
            "adi": [90.0, 30.0],
            "tier": ["Reliable", "Unreliable"],
            "guidance": ["Dependable.", "Review."],
            "magnitude": [0.01, 0.1],
        }
    )


def test_lift_gap_compares_actual_with_expected():
    gap = lift_gap(pd.DataFrame({"observed_lift": [150.0, 50.0], "modelled_effect": [200.0, 200.0]}))
    assert gap["actual"] == 100.0
    assert gap["expected"] == 200.0
    assert gap["gap"] == pytest.approx(-0.5)


def test_lift_gap_is_nan_without_a_positive_expected_lift():
    gap = lift_gap(pd.DataFrame({"observed_lift": [100.0], "modelled_effect": [-5.0]}))
    assert np.isnan(gap["gap"])
    assert "no positive expected lift" in verdict_phrase(gap["gap"])


@pytest.mark.parametrize(
    "gap, phrase",
    [
        (0.0, "about what the model expected"),
        (0.09, "about what the model expected"),
        (-0.3, "30% less than"),
        (0.79, "79% more than"),
    ],
)
def test_verdict_phrase_states_direction_and_size(gap, phrase):
    assert phrase in verdict_phrase(gap)


def test_no_promo_prediction_uses_the_flip_only_on_promo_days():
    audit = pd.DataFrame(
        {"Promo": [1, 0], "pred_actual": [1200.0, 1000.0], "pred_counterfactual": [900.0, 1300.0]}
    )
    assert list(no_promo_prediction(audit)) == [900.0, 1000.0]


def test_network_summary_lift_and_within_band_share():
    net = network_summary(make_audit(), make_adi())
    assert net["stores"] == 2
    assert net["lift"] == pytest.approx(0.1)  # effect 100 over a no-promo estimate of 1000
    assert net["within_band"] == pytest.approx(0.5)  # store 1 is +10%, store 2 is +100%
    assert net["tiers"] == {"Reliable": 1, "Mixed": 0, "Unreliable": 1}


def test_network_summary_ignores_training_period_rows():
    audit = make_audit()
    audit.loc[audit["Store"] == 2, "is_test"] = False
    net = network_summary(audit, make_adi())
    assert net["within_band"] == pytest.approx(1.0)


def test_weekly_chain_drops_partial_weeks():
    audit = make_audit()
    partial = audit[audit["Date"] < "2015-01-24"]  # ends on a Friday, partway through week 3
    weekly = weekly_chain(partial.iloc[:-2])
    assert len(weekly) == 2
    assert weekly["actual"].notna().all()


def test_store_lifts_are_a_share_of_the_baseline():
    lifts = store_lifts(make_audit(), make_adi()).set_index("Store")
    assert lifts.loc[2, "actual_pct"] == pytest.approx(0.2)
    assert lifts.loc[2, "expected_pct"] == pytest.approx(0.1)
    assert lifts.loc[2, "gap"] == pytest.approx(1.0)


def test_score_breakdown_adds_up_to_the_adi():
    rng = np.random.default_rng(3)
    rows = [
        {"Store": s, "deviation_rel": d, "is_test": True}
        for s in range(1, 9)
        for d in rng.normal(0, 0.05 * s, 30 + s)
    ]
    adi = compute_adi(pd.DataFrame(rows))
    assert (100 - score_breakdown(adi).sum(axis=1)).to_numpy() == pytest.approx(adi["adi"].to_numpy())


def test_query_explains_weekends_when_a_store_only_promotes_on_weekdays():
    audit = make_audit()
    text = answer("Store 1 on 2015-01-10", audit, make_adi())["text"]  # a Saturday
    assert "only ran on weekdays" in text


def test_query_says_nothing_about_weekends_for_a_weekday_with_no_promotion():
    text = answer("Store 1 on 2015-01-14", make_audit(), make_adi())["text"]  # a non-promo Wednesday
    assert "no audited promotion days" in text
    assert "weekdays" not in text


def test_store_chart_draws_every_promotion_period_in_one_trace():
    audit = make_audit()
    rows = audit[audit["Store"] == 1].assign(no_promo=lambda d: no_promo_prediction(d))
    fig = store_chart(rows)
    assert len(fig.layout.shapes) == 2  # two promotion weeks
    assert len(fig.data) == 4  # gaps, no-promo line, actual line, legend key


def test_landscape_chart_marks_each_point_with_its_store_number():
    lifts = store_lifts(make_audit(), make_adi())
    fig = landscape_chart(lifts)
    reliable = next(trace for trace in fig.data if trace.name == "Reliable")
    assert list(reliable.customdata) == [1]
