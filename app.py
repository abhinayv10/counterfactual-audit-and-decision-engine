"""CADE dashboard (report section 4.10). Run with: streamlit run app.py"""

import re
from html import escape

import pandas as pd
import streamlit as st

from cade import ui
from cade.adi import score_breakdown
from cade.model import MAPE_TARGET
from cade.query import answer, load_results
from cade.summary import (
    audited_rows,
    lift_gap,
    network_summary,
    no_promo_prediction,
    store_lifts,
    verdict_phrase,
    weekly_chain,
)

PAGES = ["Overview", "Audit Rankings", "Model Performance", "Query"]
RANGES = {"6 weeks": 42, "3 months": 91, "6 months": 182, "All": None}
FEATURE_NAMES = {
    "store_dow_mean_sales": "Store's usual sales for that weekday",
    "Promo": "Promotion running",
    "sales_last_7d_avg": "Sales over the past 7 days",
    "day_of_week": "Day of the week",
    "month": "Month",
    "store_mean_sales": "Store's usual sales overall",
    "promo_last_30d_count": "Promotion days in the past 30 days",
    "SchoolHoliday": "School holiday",
    "Assortment_a": "Basic assortment",
    "StoreType_a": "Store type A",
}

st.set_page_config(page_title="CADE", page_icon="◐", layout="wide")


@st.cache_resource(show_spinner="Loading the audit...")
def results():
    """Shared read-only results. A resource cache avoids copying the audit on every click."""
    data = load_results()
    audit, adi = data["audit"], data["adi"]
    costs = score_breakdown(adi).add_prefix("cost_")
    data["stores"] = store_lifts(audit, adi).join(costs).set_index("Store", drop=False)
    data["network"] = network_summary(audit, adi)
    data["weekly"] = weekly_chain(audit)
    return data


def open_store(store):
    st.session_state["page"] = "Overview"
    st.session_state["store"] = store
    st.session_state["select_nonce"] = st.session_state.get("select_nonce", 0) + 1


def go_to(page):
    st.session_state["page"] = page


def chart(fig, **kwargs):
    return st.plotly_chart(fig, width="stretch", theme=None, config=ui.CHART_CONFIG, **kwargs)


def page_head(title, muted, note):
    st.html(f'<div class="page-head"><h1>{title} <em>{muted}</em></h1><p>{note}</p></div>')


# ---------------------------------------------------------------- Overview


def chain_view(data):
    net = data["network"]
    st.html(
        '<div class="hero"><h1>'
        f'Promotions lifted sales an estimated {net["lift"]:.0%} on the days they ran. '
        f"<em>But only {net['within_band']:.0%} of stores came within 10% of what the model expected.</em></h1>"
        "<p>CADE audits every promotion a retailer ran: what would have happened without it, "
        "and where the result did not match the assumption.</p></div>"
    )
    with st.container(key="search"):
        st.text_input(
            "Look up a store", key="lookup", on_change=lookup_store, label_visibility="collapsed",
            placeholder=f"Look up a store by number, 1 to {net['stores']:,}",
        )
    error = st.session_state.pop("lookup_error", None)
    if error:
        st.html(f'<p class="section-note">{escape(error)}</p>')
    st.html(ui.chips([
        ("Promotions audited", f"{net['decisions']:,}"),
        ("Test window", f"{net['test_start']:%b %d} – {net['test_end']:%b %d, %Y}"),
        ("Estimated extra sales", f"{net['extra_sales'] / 1e6:,.0f}M"),
        ("Model error", f"{data['metrics'].loc['xgboost', 'MAPE']:.1%}"),
    ]))

    with st.container(key="panel_chain"):
        st.html(
            '<p class="section-title">What promotions did to sales</p>'
            '<p class="section-note">All stores, weekly, over the months the model never saw in training. '
            "The shaded gap is the extra sales above the model's no-promotion estimate.</p>"
        )
        chart(ui.chain_chart(data["weekly"]), key="chain_chart")

    st.html('<div style="height:18px"></div>')
    left, right = st.columns([1, 1], gap="medium")
    with left, st.container(key="panel_tiers"):
        tiers = net["tiers"]
        st.html(
            '<p class="section-title">Can each store be relied on?</p>'
            f'<p class="section-note">{tiers["Reliable"]:,} reliable, {tiers["Mixed"]:,} mixed and '
            f'{tiers["Unreliable"]:,} unreliable. Scores compare stores with one another on how closely '
            "their promotions matched the model, so a tier is relative, not a pass or fail.</p>"
            + ui.tier_bar(tiers)
        )
        st.button("See the rankings →", on_click=go_to, args=("Audit Rankings",), key="to_rankings")
    with right, st.container(key="panel_ask"):
        st.html(
            '<p class="section-title">Have a specific question?</p>'
            '<p class="section-note">Ask about a store and a date in plain English, such as '
            "“Did the promotion at Store 4 work in March 2015?”</p>"
        )
        st.button("Ask a question →", on_click=go_to, args=("Query",), key="to_query")

    st.html(
        '<div style="height:18px"></div><div class="steps">'
        '<div class="step"><div class="num">01</div><h4>Predict both outcomes</h4>'
        "<p>For every store-day, the model estimates sales with and without a promotion, "
        "keeping everything else the same.</p></div>"
        '<div class="step"><div class="num">02</div><h4>Compare with reality</h4>'
        "<p>That expected lift is compared with the actual lift over the store's recent "
        "non-promotion sales. The difference is the deviation.</p></div>"
        '<div class="step"><div class="num">03</div><h4>Score and advise</h4>'
        "<p>Each store's deviations become a 0–100 reliability score, the ADI, and a "
        "recommendation for its next promotion.</p></div></div>"
    )


def lookup_store():
    raw = st.session_state["lookup"].strip()
    st.session_state["lookup"] = ""
    if not raw:
        return
    stores = results()["stores"]
    match = re.search(r"\d+", raw)
    if match and int(match.group()) in stores.index:
        open_store(int(match.group()))
    else:
        st.session_state["lookup_error"] = f"No store matches “{raw}”. Enter a number from 1 to {len(stores):,}."


def switch_store():
    st.session_state["store"] = int(st.session_state["store_number"])


def clear_store():
    st.session_state["store"] = None


def store_view(data, store):
    row = data["stores"].loc[store]
    audit = data["audit"]
    rows = audit[audit["Store"] == store].assign(no_promo=lambda d: no_promo_prediction(d))
    gap = lift_gap(audited_rows(rows))

    st.html('<div style="height:26px"></div>')
    back, picker, _, window = st.columns([0.7, 0.95, 0.65, 1.7], vertical_alignment="center")
    back.button("← All stores", on_click=clear_store, key="back")
    with picker:
        st.session_state["store_number"] = store
        st.number_input(
            "Store number", min_value=int(data["stores"].index.min()), max_value=int(data["stores"].index.max()),
            step=1, key="store_number", on_change=switch_store, label_visibility="collapsed",
        )
    with window:
        choice = st.segmented_control(
            "Window", list(RANGES), default="3 months", required=True,
            key="range", label_visibility="collapsed",
        )

    st.html(
        f'<div class="page-head" style="padding-top:18px"><h1>Store {store}\'s promotions '
        f"<em>{verdict_phrase(gap['gap'])}.</em></h1></div>"
    )

    main, rail = st.columns([2.55, 1], gap="medium")
    with main, st.container(key="panel_store"):
        days = RANGES[choice]
        shown = rows if days is None else rows[rows["Date"] > rows["Date"].max() - pd.Timedelta(days=days)]
        split = rows.loc[rows["is_test"], "Date"].min()
        gap_text = "n/a" if pd.isna(gap["gap"]) else f"{gap['gap']:+.0%}"
        st.html(
            '<p class="section-title">Actual sales against the no-promotion estimate</p>'
            '<p class="section-note">Inside each promotion period, the shaded gap is sales above what '
            "the model estimates without the promotion.</p>"
        )
        chart(ui.store_chart(shown, split), key=f"store_chart_{store}_{choice}")
        st.html(ui.tiles([
            ("Actual lift", f"{gap['actual']:,.0f}", "Per day, over its recent non-promo sales"),
            ("Expected lift", f"{gap['expected']:,.0f}", "Per day, model with vs without promo"),
            ("Gap", gap_text, "Actual compared with expected"),
            ("Promotion days audited", f"{int(row['n_promo_days'])}", "Test period only"),
        ]))
        with st.expander("View this data as a table"):
            st.dataframe(
                shown[["Date", "Promo", "Sales", "no_promo", "baseline", "observed_lift", "modelled_effect"]]
                .sort_values("Date", ascending=False)
                .rename(columns={"no_promo": "No-promo estimate", "baseline": "Recent non-promo sales",
                                 "observed_lift": "Actual lift", "modelled_effect": "Expected lift"}),
                hide_index=True, width="stretch", height=280,
                column_config={"Date": st.column_config.DateColumn(format="YYYY-MM-DD")},
            )
    with rail, st.container(key="panel_rail"):
        st.html(ui.store_rail(row))


def overview_page(data):
    store = st.session_state.get("store")
    if store is None:
        chain_view(data)
    else:
        store_view(data, store)


# ---------------------------------------------------------------- Audit Rankings


def _open_from(key, read):
    picked = read(st.session_state.get(key))
    if picked is not None:
        open_store(picked)


def rankings_page(data):
    page_head("Which stores can you rely on?", "Click any store to open it.",
              "Each mark is a store. On the line, promotions delivered what the model expected. "
              "Above it they beat expectations; below it they fell short.")
    nonce = st.session_state.get("select_nonce", 0)
    filters, sort = st.columns([1.3, 1], vertical_alignment="center")
    with filters:
        chosen = st.pills("Tier", list(ui.TIERS), selection_mode="multi", default=list(ui.TIERS),
                          format_func=ui.tier_text, key="tiers", label_visibility="collapsed")
    with sort:
        order = st.segmented_control("Sort", ["Lowest ADI first", "Largest miss first"],
                                     default="Lowest ADI first", required=True, key="sort",
                                     label_visibility="collapsed")
    stores = data["stores"]
    table = stores[stores["tier"].isin(chosen)]
    if table.empty:
        st.info("Select at least one tier to see stores.")
        return

    with st.container(key="panel_map"):
        map_key = f"map_{nonce}"
        chart(
            ui.landscape_chart(table), key=map_key, on_select=lambda: _open_from(
                map_key, lambda s: (s["selection"]["points"] or [{}])[0].get("customdata")
            ), selection_mode="points",
        )

    table = table.sort_values("adi") if order == "Lowest ADI first" else table.sort_values("magnitude", ascending=False)
    view = pd.DataFrame({
        "Store": table["Store"],
        "Tier": table["tier"].map(ui.tier_text),
        "ADI": table["adi"],
        "Expected lift": table["expected_pct"] * 100,
        "Actual lift": table["actual_pct"] * 100,
        "Gap": table["gap"] * 100,
        "Typical miss": table["magnitude"] * 100,
    })
    st.html('<div style="height:18px"></div>')
    with st.container(key="panel_table"):
        table_key = f"table_{nonce}"
        st.dataframe(
            view, hide_index=True, width="stretch", height=420, key=table_key,
            on_select=lambda: _open_from(
                table_key,
                lambda s: int(view["Store"].iloc[s["selection"]["rows"][0]]) if s["selection"]["rows"] else None,
            ),
            selection_mode="single-row",
            column_config={
                "ADI": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
                "Expected lift": st.column_config.NumberColumn(format="%.0f%%"),
                "Actual lift": st.column_config.NumberColumn(format="%.0f%%"),
                "Gap": st.column_config.NumberColumn(format="%+.0f%%", help="Actual lift compared with expected lift"),
                "Typical miss": st.column_config.NumberColumn(format="%.0f%%", help="Average absolute daily deviation, as a share of the store's normal sales"),
            },
        )
    st.html('<p class="section-note">Lift is shown as a share of the store\'s recent non-promotion sales. '
            "Test period only. Select a row to open that store.</p>")


# ---------------------------------------------------------------- Model Performance


def performance_page(data):
    metrics = data["metrics"]
    xgb, base = metrics.loc["xgboost"], metrics.loc["linear_baseline"]
    page_head("How accurate is the model?", "Tested on days it never saw.",
              "Every estimate in CADE depends on this model, so it is tested on the last six months of "
              "data, held back completely from training.")

    left, right = st.columns([1, 1.25], gap="medium")
    with left, st.container(key="panel_hero_metric"):
        verdict = "Meets" if xgb["meets_mape_target"] else "Misses"
        st.html(
            '<div class="eyebrow">Typical prediction error (MAPE)</div>'
            f'<div class="hero-figure" style="margin-top:14px">{xgb["MAPE"]:.1%}</div>'
            f'<p class="section-note" style="margin-top:14px">{verdict} the project target of '
            f"{MAPE_TARGET:.0%} or lower.</p>"
        )
    with right, st.container(key="panel_compare"):
        def row(name, x, b, fmt, x_wins):
            return (
                f"<tr><td>{name}</td><td class=\"{'win' if x_wins else ''}\">{fmt.format(x)}</td>"
                f"<td class=\"{'' if x_wins else 'win'}\">{fmt.format(b)}</td></tr>"
            )

        st.html(
            '<p class="section-title">Against the linear baseline</p>'
            '<table class="compare" style="margin-top:8px"><tr><th>Test-period metric</th><th>XGBoost</th><th>Linear baseline</th></tr>'
            + row("MAPE (lower is better)", xgb["MAPE"], base["MAPE"], "{:.2%}", xgb["MAPE"] < base["MAPE"])
            + row("RMSE (lower is better)", xgb["RMSE"], base["RMSE"], "{:,.0f}", xgb["RMSE"] < base["RMSE"])
            + row("R² (higher is better)", xgb["R2"], base["R2"], "{:.3f}", xgb["R2"] > base["R2"])
            + "</table>"
        )

    st.html('<div style="height:18px"></div>')
    promo_rank = list(data["shap"].sort_values(ascending=False).index).index("Promo") + 1
    importance = data["shap"].rename(index=lambda name: FEATURE_NAMES.get(name, name))
    with st.container(key="panel_importance"):
        st.html(
            '<p class="section-title">What drives the predictions</p>'
            '<p class="section-note">Average effect of each input on a day\'s predicted sales (mean |SHAP|, '
            f"in sales units). Whether a promotion is running ranks #{promo_rank} of {len(data['shap'])} inputs.</p>"
        )
        chart(ui.importance_chart(importance), key="importance")

    st.html(
        '<div style="height:18px"></div><div class="steps" style="grid-template-columns:1fr"><div class="step">'
        '<div class="num">LIMITATION</div><h4>An estimate, not an experiment</h4>'
        "<p>Promotion effects come from the model's own with-and-without comparison on historical data, "
        "not from a controlled trial. They rest on the assumption that the model separates the "
        "promotion's effect from everything else that happened that day.</p></div></div>"
    )


# ---------------------------------------------------------------- Query


def set_query(text):
    st.session_state["query_text"] = text


def query_page(data):
    page_head("Ask about any store.", "In plain English.",
              "Name a store, and optionally a date or month. Answers come straight from the precomputed "
              "audit, with no model run and no external service.")
    stores = data["stores"]
    worst, best = stores["adi"].idxmin(), stores["adi"].idxmax()
    with st.container(key="ask"):
        text = st.text_input("Question", key="query_text", label_visibility="collapsed",
                             placeholder="Did the promotion at Store 4 work in March 2015?")
    suggestions = [
        f"Did the promotion at Store {worst} work in March 2015?",
        f"How did Store {best} do from 2015-05-01 to 2015-06-30?",
        "Store 4 on 2015-03-03",
    ]
    with st.container(key="suggestions", horizontal=True):
        for i, suggestion in enumerate(suggestions):
            st.button(suggestion, on_click=set_query, args=(suggestion,), key=f"suggest_{i}")

    if not text:
        return
    result = answer(text, data["audit"], data["adi"])
    rows = result["rows"]
    st.html('<div style="height:14px"></div>')
    with st.container(key="panel_answer"):
        if rows.empty:
            st.html(f'<p class="answer-head">{escape(result["text"])}</p>')
            return
        gap = lift_gap(rows)
        store = int(rows["Store"].iloc[0])
        gap_text = "n/a" if pd.isna(gap["gap"]) else f"{gap['gap']:+.0%}"
        st.html(
            f'<p class="answer-head">Store {store}\'s promotions {verdict_phrase(gap["gap"])}.</p>'
            + ui.tiles([
                ("Actual lift", f"{gap['actual']:,.0f}"),
                ("Expected lift", f"{gap['expected']:,.0f}"),
                ("Gap", gap_text),
                ("Promotion days", f"{len(rows)}"),
            ])
            + f'<p class="answer">{escape(result["text"])}</p>'
        )
        if len(rows) > 1:
            chart(ui.lift_chart(rows), key="answer_chart")
        st.button(f"Open Store {store} →", on_click=open_store, args=(store,), key="answer_open")
        with st.expander("View this data as a table"):
            st.dataframe(
                rows[["Date", "Sales", "baseline", "observed_lift", "modelled_effect", "deviation", "is_test"]]
                .rename(columns={"baseline": "Recent non-promo sales", "observed_lift": "Actual lift",
                                 "modelled_effect": "Expected lift", "is_test": "Unseen by model"}),
                hide_index=True, width="stretch",
                column_config={"Date": st.column_config.DateColumn(format="YYYY-MM-DD")},
            )


# ----------------------------------------------------------------


def main():
    st.html(ui.CSS)
    try:
        data = results()
    except FileNotFoundError:
        st.error("No audit results found. Run `python run_pipeline.py` first.")
        return
    st.session_state.setdefault("page", PAGES[0])

    with st.container(key="topbar", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.html(ui.brand(), width="content")
        page = st.segmented_control("Page", PAGES, required=True, key="page", on_change=clear_store,
                                    label_visibility="collapsed", width="content")

    {"Overview": overview_page, "Audit Rankings": rankings_page,
     "Model Performance": performance_page, "Query": query_page}[page](data)


main()
