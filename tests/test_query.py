import time

import pandas as pd
import pytest

from cade.query import answer, parse_query


def make_audit():
    dates = pd.date_range("2015-03-02", periods=4)
    return pd.DataFrame(
        {
            "Store": [4, 4, 4, 5],
            "Date": [dates[0], dates[1], pd.Timestamp("2015-05-04"), dates[0]],
            "Promo": 1,
            "is_test": [True, True, True, True],
            "observed_lift": [1100.0, 900.0, 1000.0, 500.0],
            "modelled_effect": [1000.0, 1000.0, 1000.0, 500.0],
            "deviation": [100.0, -100.0, 0.0, 0.0],
        }
    )


def make_adi():
    return pd.DataFrame(
        {"Store": [4], "adi": [82.4], "tier": ["Reliable"], "guidance": ["Dependable."]}
    )


def test_parse_store_and_iso_range():
    query = parse_query("Did the promo at store #4 work from 2015-03-01 to 2015-03-31?")
    assert query["store"] == 4
    assert query["start"] == pd.Timestamp("2015-03-01")
    assert query["end"] == pd.Timestamp("2015-03-31")


def test_parse_month_name_gives_full_month():
    query = parse_query("Store 12 in March 2015")
    assert query["start"] == pd.Timestamp("2015-03-01")
    assert query["end"] == pd.Timestamp("2015-03-31")


def test_parse_without_store_or_dates():
    assert parse_query("how are promotions doing") == {"store": None, "start": None, "end": None}


def test_answer_uses_template_numbers_and_adi():
    result = answer("Store 4 in March 2015", make_audit(), make_adi())
    assert len(result["rows"]) == 2
    assert "Store 4" in result["text"]
    assert "1,000" in result["text"]  # observed mean 1000, modelled mean 1000
    assert "+0.0%" in result["text"]
    assert "ADI is 82" in result["text"]
    assert result["source"] == "template"


def test_answer_handles_missing_store_and_empty_range():
    assert "name a store" in answer("how is it going", make_audit(), make_adi())["text"]
    assert "No audited" in answer("Store 999", make_audit(), make_adi())["text"]
    assert "no audited promotion days between" in answer(
        "Store 4 in June 2015", make_audit(), make_adi()
    )["text"]


def test_narrator_is_used_when_it_works():
    result = answer("Store 4", make_audit(), make_adi(), narrate=lambda t: "Plain English.")
    assert result["text"] == "Plain English."
    assert result["source"] == "narrated"


def test_narrator_failure_falls_back_to_template():
    def broken(_):
        raise ConnectionError("offline")

    result = answer("Store 4", make_audit(), make_adi(), narrate=broken)
    assert result["source"] == "template"
    assert "Store 4" in result["text"]


def test_slow_narrator_falls_back_to_template(monkeypatch):
    monkeypatch.setattr("cade.query.NARRATE_TIMEOUT_SECONDS", 0.2)
    result = answer("Store 4", make_audit(), make_adi(), narrate=lambda t: time.sleep(1) or "late")
    assert result["source"] == "template"
