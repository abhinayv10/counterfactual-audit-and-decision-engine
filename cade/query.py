"""Natural-language query layer over the precomputed audit (report section 4.9).

Queries are resolved against cached results, with no model inference at query time.
An optional `narrate` callable (for example an LLM call) may rephrase the numeric
result; if it fails or is slow, the deterministic template is used instead.
"""

import calendar
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from pathlib import Path

import pandas as pd

from cade.summary import lift_gap

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
NARRATE_TIMEOUT_SECONDS = 5

STORE_PATTERN = re.compile(r"\bstore\s*(?:no\.?|number|#)?\s*(\d+)", re.IGNORECASE)
ISO_DATE_PATTERN = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
MONTH_PATTERN = re.compile(
    r"\b(" + "|".join(calendar.month_name[1:]) + r")\s+(\d{4})\b", re.IGNORECASE
)


def load_results(processed_dir=PROCESSED_DIR):
    """Load the precomputed audit, ADI table, metrics and SHAP importance."""
    processed_dir = Path(processed_dir)
    audit = pd.read_csv(processed_dir / "audit.csv", parse_dates=["Date"])
    adi = pd.read_csv(processed_dir / "adi.csv")
    metrics = pd.read_csv(processed_dir / "metrics.csv", index_col=0)
    shap_importance = pd.read_csv(processed_dir / "shap_importance.csv", index_col=0)["0"]
    return {"audit": audit, "adi": adi, "metrics": metrics, "shap": shap_importance}


def parse_query(text):
    """Extract a store number and an optional inclusive date range from free text."""
    store = STORE_PATTERN.search(text)
    dates = [pd.Timestamp(d) for d in ISO_DATE_PATTERN.findall(text)]
    start = end = None
    if dates:
        start, end = min(dates), max(dates)
    else:
        month = MONTH_PATTERN.search(text)
        if month:
            number = list(calendar.month_name).index(month.group(1).capitalize())
            start = pd.Timestamp(year=int(month.group(2)), month=number, day=1)
            end = start + pd.offsets.MonthEnd(0)
    return {"store": int(store.group(1)) if store else None, "start": start, "end": end}


def _template(store, start, end, rows, adi_row):
    gap = lift_gap(rows)
    observed, modelled = gap["actual"], gap["expected"]
    deviation = "" if pd.isna(gap["gap"]) else f", a deviation of {gap['gap'] * 100:+.1f}%"
    days = len(rows)
    if days == 1:
        subject = f"Store {store}'s promotion on {start.date()}"
    else:
        subject = f"Store {store}'s {days} promotion days from {start.date()} to {end.date()}"
    text = (
        f"{subject} produced an estimated lift of {observed:,.0f} units (observed, "
        f"{'average ' if days > 1 else ''}versus its recent non-promo baseline) against a "
        f"modelled expectation of {modelled:,.0f}{deviation}."
    )
    if not rows["is_test"].all():
        text += " Some of these days are in the model's training period, so the model had seen them."
    if adi_row is not None:
        text += (
            f" Store ADI is {adi_row['adi']:.0f} ({adi_row['tier']}). {adi_row['guidance']}"
        )
    return text


def _narrate(template, narrate):
    """Return the narrator's wording, or the template if it fails or is too slow."""
    if narrate is None:
        return template
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        result = pool.submit(narrate, template).result(timeout=NARRATE_TIMEOUT_SECONDS)
        return result if isinstance(result, str) and result.strip() else template
    except (TimeoutError, Exception):
        return template
    finally:
        pool.shutdown(wait=False)


def answer(text, audit, adi, narrate=None):
    """Answer a question about a store's promotions.

    Returns a dict with `text`, the matching `rows` (empty if none) and `source`
    ("template" or "narrated").
    """
    query = parse_query(text)
    empty = audit.iloc[0:0]
    if query["store"] is None:
        return {"text": "Please name a store, for example: 'Did the promotion at Store 4 work in March 2015?'",
                "rows": empty, "source": "template"}

    store = query["store"]
    rows = audit[(audit["Store"] == store) & audit["deviation"].notna()]
    if rows.empty:
        return {"text": f"No audited promotion days were found for Store {store}.",
                "rows": empty, "source": "template"}

    start, end = query["start"], query["end"]
    if start is not None:
        store_rows = rows
        rows = rows[(rows["Date"] >= start) & (rows["Date"] <= end)]
        if rows.empty:
            message = (f"Store {store} has no audited promotion days between "
                       f"{start.date()} and {end.date()}.")
            asked_weekend = (pd.date_range(start, end).day_of_week >= 5).all()
            if asked_weekend and (store_rows["Date"].dt.day_of_week < 5).all():
                message += " This store's promotions only ran on weekdays."
            return {"text": message, "rows": empty, "source": "template"}
    start, end = rows["Date"].min(), rows["Date"].max()

    adi_rows = adi[adi["Store"] == store]
    adi_row = adi_rows.iloc[0] if len(adi_rows) else None
    template = _template(store, start, end, rows, adi_row)
    final = _narrate(template, narrate)
    return {"text": final, "rows": rows, "source": "template" if final == template else "narrated"}
