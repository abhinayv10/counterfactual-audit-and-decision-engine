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
| Rossmann data (`data/raw/`) | **Not downloaded**: needs you, see step 2 |
| `cade/model.py`, `cade/audit.py`, `cade/adi.py` (ADI + Decision Engine), `run_pipeline.py` | Written, tested on synthetic data only (17 tests pass); **not run on real data** |
| Query layer, dashboard | Not started |
| Git | `git init` done, no commits yet |

## Resume steps

1. Done: both small issues fixed and all 8 tests pass.
2. Download the data: accept the competition rules at https://www.kaggle.com/c/rossmann-store-sales/data, then put `train.csv` and `store.csv` in `data/raw/`.
3. Open Claude in VS Code in this folder and paste:

   > Read STATUS.md and CADE_Report_235890284.pdf, then continue the CADE build from the first unfinished item in "Remaining work". Start by running the tests and fixing any failures.

## Remaining work

Steps 2 to 4 are written and unit-tested on synthetic data; they still need a real-data run via `.venv/Scripts/python run_pipeline.py` (prints row counts, split, promo share by weekday, grid search, metrics, tier counts).

1. Run `cade/data.py` and `cade/features.py` on the real data and check the row counts, date split and cap.
2. Train XGBoost and the linear baseline: grid search from report 4.5, early stopping on a time-based validation split, MAPE, RMSE and R² on the test set against the MAPE <= 15% target, SHAP, and joblib output.
3. Build the counterfactual audit (report 4.6).
4. Build the ADI and Decision Engine (report 4.7, 4.8).
5. Build the query layer with template fallback (report 4.9).
6. Build the Streamlit dashboard with four tabs (report 4.10).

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
