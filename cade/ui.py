"""Design system for the dashboard: CSS, HTML components and Plotly charts.

Visual references: Linear (near-black canvas, tight headline type, hairline panels,
content beside a properties rail), Ramp (mono uppercase labels with value chips, a
search field as the hero action, dot-grid texture) and Stripe (two-tone headlines).
"""

from html import escape

import pandas as pd
import plotly.graph_objects as go

SURFACE = "#1a1a19"
PAGE = "#0d0d0d"
INK = "#f0efec"
INK_2 = "#c3c2b7"
MUTED = "#898781"
GRID = "#2c2c2a"
AXIS = "#383835"
BLUE = "#3987e5"  # categorical slot 1, dark mode
ORANGE = "#d95926"  # categorical slot 2, dark mode

TIERS = {
    "Reliable": {"color": "#0ca30c", "ink": "#ffffff", "glyph": "✔", "symbol": "circle"},
    "Mixed": {"color": "#fab219", "ink": "#0b0b0b", "glyph": "▲", "symbol": "diamond"},
    "Unreliable": {"color": "#d03b3b", "ink": "#ffffff", "glyph": "✖", "symbol": "x"},
}
CSS = """
<style>
.stApp {
  --page-bg:
    radial-gradient(900px 420px at 18% -8%, rgba(57,135,229,.16), transparent 70%),
    radial-gradient(700px 380px at 92% -12%, rgba(217,89,38,.09), transparent 70%),
    #0d0d0d;
  background: var(--page-bg);
}
[data-testid="stMain"] { overflow-x: clip; }
header[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stMainBlockContainer"] { max-width: 1200px; padding: 0 32px 96px; }
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > style) { display: none; }

/* Top bar */
[data-testid="stLayoutWrapper"]:has(> .st-key-topbar) { position: sticky; top: 0; z-index: 50; }
.st-key-topbar { position: relative; padding: 14px 0; margin-bottom: 8px; }
/* Full-bleed, and painted with the page gradient fixed to the viewport so it blends with the page behind it. */
.st-key-topbar::before {
  content: ""; position: absolute; z-index: -1; top: 0; bottom: 0; left: -100vw; right: -100vw;
  background: var(--page-bg); background-attachment: fixed;
  border-bottom: 1px solid #2c2c2a;
}
.brand { display: flex; align-items: center; gap: 10px; white-space: nowrap; }
.brand b { font-size: 17px; font-weight: 600; letter-spacing: -.02em; color: #f0efec; }
.brand span { font-size: 13px; color: #898781; }
.logo {
  width: 18px; height: 18px; flex: none; border-radius: 50%; border: 1.5px solid #f0efec; box-sizing: border-box;
  background: linear-gradient(90deg, #f0efec 50%, transparent 50%);
}
[data-testid="stButtonGroup"] button {
  border: 0 !important; background: transparent !important; color: #c3c2b7 !important;
  border-radius: 999px !important; padding: 5px 14px !important; min-height: 32px;
  transition: color .12s, background .12s;
}
[data-testid="stButtonGroup"] button:hover { color: #f0efec !important; background: rgba(255,255,255,.07) !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[aria-pressed="true"] { background: #f0efec !important; color: #0b0b0b !important; }
[data-testid="stButtonGroup"] button[aria-checked="true"] p,
[data-testid="stButtonGroup"] button[aria-pressed="true"] p { color: #0b0b0b !important; font-weight: 550; }

/* Type */
.eyebrow {
  font-family: 'JetBrains Mono', Consolas, monospace; font-size: 11.5px; letter-spacing: .08em;
  text-transform: uppercase; color: #898781;
}
.hero { padding: 44px 0 24px; position: relative; }
.hero::before {
  content: ""; position: absolute; inset: 0 -32px; z-index: -1;
  background-image: radial-gradient(rgba(240,239,236,.11) 1px, transparent 1px);
  background-size: 18px 18px;
  -webkit-mask-image: linear-gradient(120deg, transparent 45%, #000 100%);
  mask-image: linear-gradient(120deg, transparent 45%, #000 100%);
}
.hero h1, .page-head h1 {
  font-family: Inter, system-ui, sans-serif; font-weight: 600; letter-spacing: -.035em;
  line-height: 1.05; color: #f0efec; padding: 0; margin: 0;
}
.hero h1 { font-size: 48px; max-width: 1040px; }
.hero h1 em, .page-head h1 em { font-style: normal; color: #898781; }
.hero p, .page-head p { font-size: 17px; line-height: 1.5; color: #c3c2b7; max-width: 680px; margin: 18px 0 0; }
.page-head { padding: 44px 0 24px; }
.page-head h1 { font-size: 44px; }
.section-title { font-size: 21px; font-weight: 600; letter-spacing: -.02em; color: #f0efec; margin: 0; }
.section-note { font-size: 14px; line-height: 1.5; color: #898781; margin: 5px 0 0; }

/* Ramp-style label + value chip strip */
.chips { display: flex; flex-wrap: wrap; gap: 8px 22px; padding: 14px 0 30px; }
.chip { display: flex; align-items: center; gap: 8px; }
.chip code {
  font-family: 'JetBrains Mono', Consolas, monospace; font-size: 12px; font-variant-numeric: tabular-nums;
  background: #1a1a19; color: #f0efec; border: 1px solid #2c2c2a; padding: 2px 7px; border-radius: 5px;
}

/* Panels: Linear's bordered app window */
[class*="st-key-panel"] {
  background: #1a1a19; border: 1px solid #2c2c2a; border-radius: 14px; padding: 22px 24px;
  box-shadow: 0 1px 0 rgba(255,255,255,.04) inset, 0 24px 60px -30px rgba(0,0,0,.8);
}

/* Stat tiles */
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 12px 26px; margin-top: 18px; }
.tile .label { font-size: 13px; color: #898781; }
.tile .value { font-size: 27px; font-weight: 600; letter-spacing: -.025em; color: #f0efec; margin-top: 2px; }
.tile .sub { font-size: 12.5px; color: #898781; margin-top: 2px; }
.hero-figure { font-size: 88px; font-weight: 600; letter-spacing: -.045em; line-height: 1; color: #f0efec; }

/* Tier segmented bar */
.segbar { display: flex; gap: 2px; height: 28px; margin-top: 14px; }
.segbar div {
  border-radius: 4px; display: flex; align-items: center; padding-left: 9px;
  font-size: 12.5px; font-weight: 600; min-width: 0;
}
.legend { display: flex; flex-wrap: wrap; gap: 6px 20px; margin-top: 12px; font-size: 13px; color: #c3c2b7; }
.badge { display: inline-flex; align-items: center; gap: 6px; }
.ticon {
  width: 16px; height: 16px; flex: none; display: inline-flex; align-items: center; justify-content: center;
  border-radius: 50%; font-size: 10px; line-height: 1; font-weight: 700;
}
.ticon.mixed { border-radius: 0; clip-path: polygon(50% 0, 100% 100%, 0 100%); padding-top: 4px; box-sizing: border-box; }
.st-key-panel_tiers, .st-key-panel_ask { min-height: 282px; justify-content: space-between; }

/* How it works */
.steps { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1px; background: #2c2c2a;
  border: 1px solid #2c2c2a; border-radius: 14px; overflow: hidden; }
.step { background: #111110; padding: 20px 22px; }
.step .num { font-family: 'JetBrains Mono', Consolas, monospace; font-size: 11.5px; color: #898781; }
.step h4 { font-size: 15.5px; font-weight: 600; color: #f0efec; letter-spacing: -.01em; margin: 8px 0 4px; padding: 0; }
.step p { font-size: 14px; line-height: 1.5; color: #c3c2b7; margin: 0; }

/* Properties rail */
.rail h5 { font-family: 'JetBrains Mono', Consolas, monospace; font-size: 11px; font-weight: 400; letter-spacing: .08em;
  text-transform: uppercase; color: #898781; margin: 22px 0 10px; padding: 0; }
.rail h5:first-child { margin-top: 0; }
.adi-row { display: flex; align-items: baseline; justify-content: space-between; }
.adi-row .num { font-size: 46px; font-weight: 600; letter-spacing: -.035em; line-height: 1; color: #f0efec; }
.meter { height: 6px; border-radius: 3px; background: #2c2c2a; margin-top: 12px; overflow: hidden; }
.meter div { height: 100%; border-radius: 3px; }
.cost { margin-top: 12px; }
.cost .top { display: flex; justify-content: space-between; font-size: 13px; color: #c3c2b7; }
.cost .top span:last-child { color: #898781; font-variant-numeric: tabular-nums; }
.cost .track { height: 4px; border-radius: 2px; background: #2c2c2a; margin-top: 5px; overflow: hidden; }
.cost .track div { height: 100%; background: #c3c2b7; border-radius: 2px; }
.guidance { font-size: 14px; line-height: 1.5; color: #f0efec; margin: 0; }

/* Controls */
.st-key-search { max-width: 560px; }
.st-key-search input { font-size: 16px; height: 50px; background: #1a1a19; }
.st-key-search [data-baseweb="input"] { border-radius: 12px; }
.st-key-ask input { font-size: 18px; height: 54px; background: #1a1a19; }
.st-key-ask [data-baseweb="input"] { border-radius: 12px; }
.st-key-suggestions button {
  border-radius: 999px; background: transparent; border: 1px solid #2c2c2a; color: #c3c2b7; font-size: 13.5px;
}
.st-key-suggestions button:hover { border-color: #898781; color: #f0efec; background: rgba(255,255,255,.04); }
.st-key-ghost button { border-radius: 999px; }

.compare { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
.compare th { font-weight: 400; font-size: 13px; color: #898781; text-align: right; padding: 8px 0; border-bottom: 1px solid #2c2c2a; }
.compare th:first-child, .compare td:first-child { text-align: left; }
.compare td { font-size: 15px; color: #c3c2b7; text-align: right; padding: 11px 0; border-bottom: 1px solid #2c2c2a; }
.compare td.win { color: #f0efec; font-weight: 600; }
.compare tr:last-child td { border-bottom: 0; }
.answer { font-size: 15px; line-height: 1.6; color: #c3c2b7; margin: 14px 0 0; }
.answer-head { font-size: 27px; font-weight: 600; letter-spacing: -.025em; line-height: 1.2; color: #f0efec; margin: 0; }

@media (max-width: 900px) {
  .hero h1 { font-size: 40px; } .page-head h1 { font-size: 32px; }
  .steps { grid-template-columns: 1fr; }
}
</style>
"""


def icon(tier):
    """CSS shape plus glyph; st.html strips SVG. Shape and glyph mean tier is never color alone."""
    spec = TIERS[tier]
    glyph = "!" if tier == "Mixed" else spec["glyph"]
    return (
        f'<span class="ticon {tier.lower()}" aria-hidden="true" '
        f'style="background:{spec["color"]};color:{spec["ink"]}">{glyph}</span>'
    )


def badge(tier):
    return f'<span class="badge">{icon(tier)}{escape(tier)}</span>'


def tier_text(tier):
    """Plain-text tier label for places that cannot hold HTML, such as table cells."""
    return f"{TIERS[tier]['glyph']} {tier}"


def brand():
    return (
        '<div class="brand"><span class="logo" aria-hidden="true"></span>'
        "<b>CADE</b><span>Counterfactual Audit &amp; Decision Engine</span></div>"
    )


def chips(items):
    parts = "".join(
        f'<div class="chip"><span class="eyebrow">{escape(k)}</span><code>{escape(v)}</code></div>'
        for k, v in items
    )
    return f'<div class="chips">{parts}</div>'


def tiles(items):
    """Stat tiles from (label, value, optional sub) tuples."""
    parts = ""
    for item in items:
        label, value, sub = (*item, None)[:3]
        note = f'<div class="sub">{escape(sub)}</div>' if sub else ""
        parts += (
            f'<div class="tile"><div class="label">{escape(label)}</div>'
            f'<div class="value">{escape(value)}</div>{note}</div>'
        )
    return f'<div class="tiles">{parts}</div>'


def tier_bar(counts):
    total = sum(counts.values())
    blocks = legend = ""
    for name, count in counts.items():
        share = count / total
        label = f"{share:.0%}" if share >= 0.05 else ""
        blocks += (
            f'<div title="{name}: {count:,} stores ({share:.0%})" style="flex:{count} 0 0;'
            f'background:{TIERS[name]["color"]};color:{TIERS[name]["ink"]}">{label}</div>'
        )
        legend += badge(name)
    return f'<div class="segbar" role="img" aria-label="Stores by tier">{blocks}</div><div class="legend">{legend}</div>'


COST_LABELS = {
    "magnitude": ("Misses its expected lift", 40),
    "inconsistency": ("Erratic from day to day", 30),
    "low_sample": ("Too little promo history", 20),
    "bias": ("Always leans one way", 10),
}


def store_rail(row):
    tier = row["tier"]
    costs = ""
    for name, (label, maximum) in COST_LABELS.items():
        value = row[f"cost_{name}"]
        costs += (
            f'<div class="cost"><div class="top"><span>{label}</span><span>{"&minus;" if value >= 0.5 else ""}{value:.0f} of {maximum}</span></div>'
            f'<div class="track"><div style="width:{value / maximum:.0%}"></div></div></div>'
        )
    return (
        '<div class="rail"><h5>Reliability score (ADI)</h5>'
        f'<div class="adi-row"><span class="num">{row["adi"]:.0f}</span>{badge(tier)}</div>'
        f'<div class="meter"><div style="width:{row["adi"]:.0f}%;background:{TIERS[tier]["color"]}"></div></div>'
        f"<h5>What cost it points</h5>{costs}"
        f'<h5>Recommendation</h5><p class="guidance">{escape(row["guidance"])}</p></div>'
    )


# ---------------------------------------------------------------- charts


def _base_layout(height, **extra):
    layout = dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, system-ui, 'Segoe UI', sans-serif", color=INK_2, size=13),
        margin=dict(l=0, r=8, t=8, b=0),
        legend=dict(orientation="h", x=0, y=1.1, font=dict(color=INK_2), bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#0d0d0d", bordercolor=AXIS, font=dict(color=INK, size=13)),
        xaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=MUTED), showgrid=False, automargin=True),
        yaxis=dict(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=MUTED), automargin=True),
    )
    layout.update(extra)
    return layout


def _spike(axis):
    axis.update(showspikes=True, spikecolor=MUTED, spikethickness=1, spikemode="across", spikesnap="cursor", spikedash="solid")
    return axis


CHART_CONFIG = {"displayModeBar": False}


def chain_chart(weekly):
    fig = go.Figure()
    fig.add_scatter(
        x=weekly["Date"], y=weekly["no_promo"], name="Model estimate with no promotions",
        mode="lines", line=dict(color=ORANGE, width=2), hovertemplate="%{y:,.3s}<extra>No promotions</extra>",
    )
    fig.add_scatter(
        x=weekly["Date"], y=weekly["actual"], name="Actual sales", mode="lines",
        line=dict(color=BLUE, width=2), fill="tonexty", fillcolor="rgba(57,135,229,.12)",
        hovertemplate="%{y:,.3s}<extra>Actual</extra>",
    )
    peak = weekly.loc[(weekly["actual"] - weekly["no_promo"]).idxmax()]
    fig.add_annotation(
        x=peak["Date"], y=peak["actual"], text="Promotion weeks rise above the estimate",
        showarrow=False, yshift=16, font=dict(color=INK_2, size=13),
    )
    layout = _base_layout(340, hovermode="x unified")
    layout["yaxis"].update(tickformat="~s", title=None)
    _spike(layout["xaxis"])
    layout["legend"]["y"] = 1.14
    fig.update_layout(**layout)
    return fig


def _promo_stretches(rows):
    """Runs of consecutive promo rows, so each promotion period is one block."""
    runs = (rows["Promo"] != rows["Promo"].shift()).cumsum()
    return [g for _, g in rows[rows["Promo"] == 1].groupby(runs[rows["Promo"] == 1])]


def store_chart(rows, split_date=None):
    half_day = pd.Timedelta(hours=12)
    fig = go.Figure()
    gap_x, gap_y = [], []
    for stretch in _promo_stretches(rows):
        fig.add_vrect(
            x0=stretch["Date"].iloc[0] - half_day, x1=stretch["Date"].iloc[-1] + half_day,
            fillcolor="rgba(240,239,236,.055)", line_width=0, layer="below",
        )
        gap_x += [*stretch["Date"], *stretch["Date"][::-1], None]
        gap_y += [*stretch["Sales"], *stretch["no_promo"][::-1], None]
    # One trace for every shaded gap: a trace per period makes long windows slow to draw.
    fig.add_scatter(
        x=gap_x, y=gap_y, fill="toself", fillcolor="rgba(57,135,229,.16)", line=dict(width=0),
        mode="lines", hoverinfo="skip", showlegend=False,
    )
    fig.add_scatter(
        x=rows["Date"], y=rows["no_promo"], name="Model estimate with no promotion", mode="lines",
        line=dict(color=ORANGE, width=2), hovertemplate="%{y:,.0f}<extra>No promotion</extra>",
    )
    fig.add_scatter(
        x=rows["Date"], y=rows["Sales"], name="Actual sales", mode="lines",
        line=dict(color=BLUE, width=2), hovertemplate="%{y:,.0f}<extra>Actual</extra>",
    )
    fig.add_scatter(
        x=[None], y=[None], mode="markers", name="Promotion period",
        marker=dict(symbol="square", size=12, color="rgba(240,239,236,.2)"),
    )
    if split_date is not None and rows["Date"].min() < split_date:
        fig.add_vline(x=split_date, line=dict(color=MUTED, width=1))
        fig.add_annotation(
            x=split_date, y=1, yref="paper", text="Unseen by the model from here", showarrow=False,
            xanchor="left", xshift=6, font=dict(color=MUTED, size=12),
        )
    layout = _base_layout(360, hovermode="x unified")
    _spike(layout["xaxis"])
    layout["legend"]["y"] = 1.13
    fig.update_layout(**layout)
    return fig


def landscape_chart(lifts):
    """Each store's expected lift against its actual lift, with a line marking 'as expected'."""
    fig = go.Figure()
    # The range follows the bulk of stores, so one extreme store cannot flatten the chart.
    values = pd.concat([lifts["expected_pct"], lifts["actual_pct"]]) * 100
    low, high = values.quantile(0.002), values.quantile(0.998)
    pad = (high - low) * 0.04
    low, high = low - pad, high + pad
    outside = (~(lifts["expected_pct"] * 100).between(low, high) | ~(lifts["actual_pct"] * 100).between(low, high)).sum()
    fig.add_scatter(
        x=[low, high], y=[low, high], mode="lines", line=dict(color=MUTED, width=1),
        hoverinfo="skip", showlegend=False,
    )
    for tier, spec in TIERS.items():
        group = lifts[lifts["tier"] == tier]
        fig.add_scatter(
            x=group["expected_pct"] * 100, y=group["actual_pct"] * 100, mode="markers", name=tier,
            customdata=group["Store"].astype(int).tolist(),
            text=[f"ADI {adi:.0f} · {tier}" for adi in group["adi"]],
            marker=dict(
                color=spec["color"], size=9, symbol=spec["symbol"],
                line=dict(color=SURFACE, width=1), opacity=0.9,
            ),
            hovertemplate=(
                "<b>Store %{customdata}</b><br>Expected lift %{x:.0f}%<br>Actual lift %{y:.0f}%"
                "<br>%{text}<extra></extra>"
            ),
        )
    fig.add_annotation(x=0.02, y=0.98, xref="paper", yref="paper", text="Beat expectations", showarrow=False,
                       xanchor="left", font=dict(color=MUTED, size=13))
    short = "Fell short" + (f"  ·  {outside} extreme stores off chart, see table" if outside else "")
    fig.add_annotation(x=0.98, y=0.02, xref="paper", yref="paper", text=short, showarrow=False,
                       xanchor="right", font=dict(color=MUTED, size=13))
    layout = _base_layout(460, hovermode="closest", dragmode="pan", clickmode="event+select")
    layout["xaxis"].update(title=dict(text="Expected lift (% of the store's normal sales)", font=dict(color=MUTED)),
                           ticksuffix="%", showgrid=True, range=[low, high])
    layout["yaxis"].update(title=dict(text="Actual lift (% of normal sales)", font=dict(color=MUTED)),
                           ticksuffix="%", range=[low, high])
    layout["margin"].update(l=8, b=8)
    fig.update_layout(**layout)
    return fig


def importance_chart(importance):
    top = importance.sort_values().tail(8)
    fig = go.Figure(go.Bar(
        x=top.values, y=top.index, orientation="h", marker=dict(color=BLUE, cornerradius=4),
        text=[f"{v:,.0f}" for v in top.values], textposition="outside", cliponaxis=False,
        textfont=dict(color=INK_2), hovertemplate="%{y}: %{x:,.0f} sales units<extra></extra>",
    ))
    layout = _base_layout(44 * len(top), bargap=0.55, hovermode="closest")
    layout["xaxis"].update(visible=False)
    layout["yaxis"].update(tickfont=dict(color=INK_2, size=14), linecolor="rgba(0,0,0,0)", showgrid=False)
    layout["margin"].update(r=60)
    fig.update_layout(**layout)
    return fig


def _with_breaks(rows, column):
    """Dates and values with a gap between promotion periods, so lines do not bridge them."""
    dates, values, previous = [], [], None
    for date, value in zip(rows["Date"], rows[column]):
        if previous is not None and (date - previous).days > 3:
            dates.append(None)
            values.append(None)
        dates.append(date)
        values.append(value)
        previous = date
    return dates, values


def lift_chart(rows):
    fig = go.Figure()
    rows = rows.sort_values("Date")
    for column, name, color in (
        ("modelled_effect", "Expected lift", ORANGE),
        ("observed_lift", "Actual lift", BLUE),
    ):
        dates, values = _with_breaks(rows, column)
        fig.add_scatter(
            x=dates, y=values, name=name, mode="lines+markers",
            line=dict(color=color, width=2),
            marker=dict(color=color, size=8, line=dict(color=SURFACE, width=2)),
            hovertemplate="%{y:,.0f}<extra>" + name + "</extra>",
        )
    layout = _base_layout(300, hovermode="x unified")
    _spike(layout["xaxis"])
    layout["yaxis"].update(tickformat=",.0f")
    layout["legend"]["y"] = 1.16
    fig.update_layout(**layout)
    return fig
