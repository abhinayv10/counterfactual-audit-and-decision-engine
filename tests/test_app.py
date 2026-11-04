"""Smoke tests that run the dashboard against the real pipeline outputs."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")

pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "processed" / "audit.csv").exists(),
    reason="needs the outputs of run_pipeline.py",
)


def run(**state):
    app = AppTest.from_file(APP, default_timeout=180)
    for key, value in state.items():
        app.session_state[key] = value
    return app.run()


@pytest.mark.parametrize("page", ["Overview", "Audit Rankings", "Model Performance", "Query"])
def test_each_page_renders_without_errors(page):
    assert not run(page=page).exception


def test_store_lookup_opens_exactly_the_store_asked_for():
    app = run()
    app.text_input(key="lookup").set_value("72").run()
    assert not app.exception
    assert app.session_state["store"] == 72


def test_unknown_store_lookup_stays_on_the_overview_and_says_why():
    app = run()
    app.text_input(key="lookup").set_value("99999").run()
    assert not app.exception
    assert "store" not in app.session_state or app.session_state["store"] is None
    assert any("No store matches" in block.proto.body for block in app.get("html"))


def test_store_page_renders_without_errors():
    assert not run(store=4).exception


def test_query_suggestion_answers_the_question():
    app = run(page="Query")
    app.button(key="suggest_2").click().run()
    assert not app.exception
    assert any("Store 4" in block.proto.body for block in app.get("html"))
