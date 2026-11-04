# CADE build: status and how to resume

Checkpoint: 2026-11-04. The spec is `CADE_Report_235890284.pdf`, a phase 1 report, so it has no results yet by design.

## State

| Item | Status |
|---|---|
| Project files (`requirements.txt`, `.gitignore`, `pyproject.toml`) | Written |
| `cade/data.py` (load, clean, split, cap) | Written, tested on small fixtures only |
| `cade/features.py` (features, one-hot matrix) | Written, tested on small fixtures only; deprecation warning fixed |
| `tests/test_pipeline.py` | 8 passed (the failing test now disables the cap with `cap_quantile=1.0`) |
| `.venv` | Installed (xgboost 3.4.1, pandas 3.1.0, scikit-learn 1.9.1, streamlit 1.66.1, shap 0.54.1) |
| Rossmann data (`data/raw/`) | Downloaded and extracted (git-ignored) |
| `cade/model.py`, `cade/audit.py`, `cade/adi.py` (ADI + Decision Engine), `run_pipeline.py` | Written and **run on real data** (`run_pipeline.py`); 18 tests pass |
| `cade/query.py` (query layer + template fallback, optional `narrate` hook), `app.py` (4-tab Streamlit dashboard) | Written; 26 tests pass; app loads and responds with no errors in Streamlit's headless AppTest; **not yet inspected visually in a browser** |
| Git | `git init` done, no commits yet |

## Real-data results (2026-11-04)

- 1,017,209 raw rows -> 844,338 after cleaning; 1,115 stores; 2013-01-01 to 2015-07-31; test starts 2015-01-24 (21% of rows).
- **Promo share is exactly 0 on Saturday and Sunday**: promos are weekday-only, so weekend flips are unsupported (32% of non-promo rows).
- Test metrics: XGBoost MAPE 10.78%, RMSE 1,167, R2 0.854 (target <= 15% met); linear baseline MAPE 13.00%, RMSE 1,307, R2 0.817.
- First run without store-level features gave MAPE 15.57% (missed target). Error was concentrated on Sundays (MAPE 55%), because the model could not tell stores apart. Added `store_mean_sales` and `store_dow_mean_sales` (fitted on training dates only), not in report Table 4.1/4.2, so the report must list them.
- ADI: min-max now clips each input at the 5th/95th percentile; without it 1,044 of 1,115 stores were Reliable. Now about 544 Reliable / 445 Mixed / 126 Unreliable. `low_sample` is nearly constant on the test window (about 72 promo days per store).
- Mean modelled promo effect about 2,170 vs mean observed lift about 2,295.

## Remaining work

1. Done: pipeline, audit, ADI, Decision Engine, query layer, dashboard (`streamlit run app.py`).
2. Look at the dashboard in a browser and fix any layout problems.
3. Update the final report with the differences and findings listed in this file.
4. Optional: plug an LLM narrator into `answer(..., narrate=...)`; the template fallback already works without one.

## Decisions already made in the code

These differ from, or add to, the report, so the final report should reflect them.

- **Python 3.13**: this is what the machine has; the report says 3.11.
- **Zero-sale open days are dropped**, because MAPE is undefined on them.
- **The sales cap is fitted on training dates only**. `SalesCapped` is for training and rolling features; `Sales` stays raw for evaluation.
- **`Customers` is excluded**: it is known only after the day ends and is affected by the promotion.
- **Rolling windows are calendar-based** and exclude the current day. `sales_last_7d_avg` averages the open days within the prior 7 calendar days, so it can be NaN. XGBoost accepts that, but the linear baseline will need imputation.

## Open design issues to settle during the build

- **ADI direction**: as written, higher consistency and more sample data would lower the ADI. Invert those inputs before weighting, and handle low-sample stores explicitly, since a weighted sum cannot down-weight them.
- **Weekend promos**: from memory, Rossmann promos run only on weekdays. Check this in the data. If true, do not flip `Promo` to 1 on weekends, because the model has never seen that case.
- **In-sample audit**: auditing every store-day means about 80% of rows were used in training. Report test-period results separately, or use out-of-fold predictions.
- **Baseline definition**: the report's "recent baseline" is undefined, and a 7-day average includes earlier promo days. Define it from non-promo days.

## How the open design issues were settled in code

- **ADI direction**: inputs are oriented higher = worse (magnitude, inconsistency = std of deviation, low_sample = 1 - confidence, bias = |mean|/mean|dev|), min-max scaled, weighted, then ADI = 100 - 100 * score. Stores with fewer than 10 promo days get `low_sample_flag` and provisional guidance.
- **Weekend promos**: the audit marks each flip `flip_supported` by whether (day_of_week, Promo) occurred in training. Still to check on the real data: promo share by weekday.
- **In-sample audit**: the audit covers all rows with an `is_test` column; ADI uses test-period rows only by default.
- **Baseline**: mean capped sales on the store's non-promo days in the prior 28 calendar days, excluding today. Does not adjust for weekday mix (a limitation for the report).
- **Deviation**: defined on promo days only: (capped sales - baseline) - (pred with Promo=1 - pred with Promo=0).

## Report fixes for later

- Leftovers from another project: "CLEARS-style pipelines" and "delay minutes" (p13), "delay and demand prediction" (p9-10), a stray "-R" (p14).
- Table references: weights are cited as 4.4 (actually 4.3), rules as 4.5 (actually 4.4), dashboard tabs as 4.3 (actually 4.5).
- Figure numbers jump from 4.2 to 4.4.
