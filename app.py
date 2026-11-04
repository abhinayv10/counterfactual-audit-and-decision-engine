"""CADE dashboard (report section 4.10). Run with: streamlit run app.py"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cade.model import MAPE_TARGET
from cade.query import answer, load_results

BLUE, ORANGE = "#2a78d6", "#eb6834"  # categorical slots 1 and 2
TIER_COLORS = {"Reliable": "#0ca30c", "Mixed": "#fab219", "Unreliable": "#d03b3b"}  # status palette
TIER_ICONS = {"Reliable": "✔", "Mixed": "▲", "Unreliable": "✖"}  # tier is never conveyed by color alone
MODEL_LABELS = {"xgboost": "XGBoost", "linear_baseline": "Linear baseline"}

st.set_page_config(page_title="CADE", layout="wide")


@st.cache_data(show_spinner="Loading audit results...")
def results():
    return load_results()


def tier_label(tier):
    return f"{TIER_ICONS[tier]} {tier}"


def overview_tab(audit, adi):
    store = st.selectbox("Store", sorted(adi["Store"]), key="overview_store")
    rows = audit[audit["Store"] == store]
    promo = rows[rows["Promo"] == 1]
    split = rows.loc[rows["is_test"], "Date"].min()

    fig = go.Figure()
    fig.add_scatter(x=rows["Date"], y=rows["Sales"], mode="lines", name="Daily sales",
                    line=dict(color=BLUE, width=1.5))
    fig.add_scatter(x=promo["Date"], y=promo["Sales"], mode="markers", name="Promotion day",
                    marker=dict(color=ORANGE, size=6, line=dict(color="white", width=1)))
    if pd.notna(split):
        fig.add_vline(x=split, line=dict(color="#898781", dash="dot"),
                      annotation_text="test period starts", annotation_position="top left")
    fig.update_layout(height=420, yaxis_title="Sales", margin=dict(t=30, b=10),
                      legend=dict(orientation="h", y=1.1), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    info = adi[adi["Store"] == store].iloc[0]
    left, mid, right = st.columns(3)
    left.metric("ADI (0-100, higher = more reliable)", f"{info['adi']:.0f}")
    mid.metric("Tier", tier_label(info["tier"]))
    right.metric("Promo days audited (test period)", int(info["n_promo_days"]))
    st.info(info["guidance"])


def rankings_tab(adi):
    counts = adi["tier"].value_counts().reindex(list(TIER_COLORS)).fillna(0)
    bars = go.Figure(go.Bar(
        x=[tier_label(t) for t in counts.index], y=counts.values,
        marker_color=[TIER_COLORS[t] for t in counts.index],
        text=counts.values.astype(int), textposition="outside",
    ))
    bars.update_layout(height=300, yaxis_title="Stores", margin=dict(t=20, b=10))
    st.plotly_chart(bars, width="stretch")

    chosen = st.multiselect("Tiers", list(TIER_COLORS), default=list(TIER_COLORS))
    order = st.radio("Sort by", ["ADI (lowest first)", "Deviation magnitude (largest first)"],
                     horizontal=True)
    table = adi[adi["tier"].isin(chosen)].copy()
    if order.startswith("ADI"):
        table = table.sort_values("adi")
    else:
        table = table.sort_values("magnitude", ascending=False)
    table["tier"] = table["tier"].map(tier_label)
    st.dataframe(
        table[["Store", "adi", "tier", "magnitude", "mean_deviation_rel", "n_promo_days", "guidance"]]
        .rename(columns={"adi": "ADI", "magnitude": "mean |deviation| (rel.)",
                         "mean_deviation_rel": "mean deviation (rel.)"}),
        hide_index=True, width="stretch",
        column_config={"ADI": st.column_config.NumberColumn(format="%.0f"),
                       "mean |deviation| (rel.)": st.column_config.NumberColumn(format="%.3f"),
                       "mean deviation (rel.)": st.column_config.NumberColumn(format="%+.3f")},
    )
    st.caption("Negative deviation means actual lift fell short of the modelled lift.")


def performance_tab(metrics, shap_importance):
    table = metrics.rename(index=MODEL_LABELS)
    st.dataframe(
        table.rename(columns={"meets_mape_target": f"MAPE <= {MAPE_TARGET:.0%}"}).style.format(
            {"MAPE": "{:.2%}", "RMSE": "{:,.0f}", "R2": "{:.3f}"}),
        width="stretch",
    )
    cols = st.columns(3)
    for col, name, fmt in zip(cols, ["MAPE", "RMSE", "R2"], ["{:.1%}", "{:,.0f}", "{:.3f}"]):
        fig = go.Figure(go.Bar(
            x=table.index, y=table[name], marker_color=[BLUE, ORANGE],
            text=[fmt.format(v) for v in table[name]], textposition="outside",
        ))
        if name == "MAPE":
            fig.add_hline(y=MAPE_TARGET, line=dict(color="#898781", dash="dot"),
                          annotation_text=f"target {MAPE_TARGET:.0%}")
        fig.update_layout(height=300, title=name, margin=dict(t=40, b=10))
        col.plotly_chart(fig, width="stretch")
    st.caption("Test period only. Lower is better for MAPE and RMSE; higher is better for R2.")

    top = shap_importance.sort_values().tail(15)
    fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color=BLUE))
    fig.update_layout(height=450, title="Feature importance (mean |SHAP|, XGBoost)",
                      xaxis_title="Mean |SHAP value| (sales units)", margin=dict(t=40, b=10))
    st.plotly_chart(fig, width="stretch")


def query_tab(audit, adi):
    st.write("Ask about a store's promotions, e.g. *Did the promotion at Store 4 work in March 2015?* "
             "Dates can be `YYYY-MM-DD` or a month and year.")
    text = st.text_input("Question", key="query_text")
    if text:
        result = answer(text, audit, adi)
        st.write(result["text"])
        if len(result["rows"]):
            st.dataframe(
                result["rows"][["Date", "Sales", "baseline", "observed_lift", "modelled_effect",
                                "deviation", "is_test"]],
                hide_index=True, width="stretch",
            )
    st.caption("Answers come from the precomputed audit table, with no model run at query time. "
               "Wording is a fixed template; an optional LLM narrator can be plugged in via "
               "`answer(..., narrate=...)` and falls back to the template if it fails or is slow.")


def main():
    st.title("CADE: Counterfactual Audit & Decision Engine")
    try:
        data = results()
    except FileNotFoundError:
        st.error("No audit results found. Run `python run_pipeline.py` first.")
        return
    tabs = st.tabs(["Overview", "Audit Rankings", "Model Performance", "Query"])
    with tabs[0]:
        overview_tab(data["audit"], data["adi"])
    with tabs[1]:
        rankings_tab(data["adi"])
    with tabs[2]:
        performance_tab(data["metrics"], data["shap"])
    with tabs[3]:
        query_tab(data["audit"], data["adi"])


main()
