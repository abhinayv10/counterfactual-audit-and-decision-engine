# CADE: Counterfactual Audit & Decision Engine

**Did that promotion actually work, or would those sales have happened anyway?**

CADE is a decision-intelligence system that audits every promotion a retailer ran. It estimates what sales would have looked like under the opposite decision, compares that estimate with what really happened, scores each store on how closely results matched expectations, and turns the score into plain-language guidance.

It is built on the public [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales) dataset (1,115 stores, about 2.5 years of daily records) using only open-source tools.

![CADE overview page](docs/images/overview.png)

## Contents

- [Results at a glance](#results-at-a-glance)
- [Why this project exists](#why-this-project-exists)
- [Quick start](#quick-start)
- [The dashboard](#the-dashboard)
- [How it works](#how-it-works)
- [Key findings from the real data](#key-findings-from-the-real-data)
- [How far to trust the results](#how-far-to-trust-the-results)
- [Output files](#output-files)
- [Project structure](#project-structure)
- [Testing](#testing)
- [Differences from the phase 1 report](#differences-from-the-phase-1-report)
- [Future work](#future-work)
- [Tech stack](#tech-stack)
- [References](#references)
- [Project details](#project-details)

## Results at a glance

All figures come from the held-out test period (2015-01-24 to 2015-07-31), which the model never saw during training.

| Measure | Result |
|---|---|
| Promotion decisions audited | 376,875 store-days (80,635 in the test period) |
| XGBoost test error (MAPE) | **10.78%**, against a target of 15% or lower |
| XGBoost RMSE / R² | 1,167 / 0.854 |
| Linear baseline MAPE / RMSE / R² | 13.00% / 1,307 / 0.817 |
| Estimated sales lift on promotion days | **+36%**, about 173M in extra sales over the test period |
| Stores within 10% of their expected lift | **19%** (28 to 32% under alternative baselines, [see below](#how-far-to-trust-the-results)) |
| ADI tiers | 544 Reliable, 445 Mixed, 126 Unreliable |
| Automated tests | 50 passing |

These are model-based estimates, not results of a controlled experiment. Sales figures use the dataset's own unit, which it does not label with a currency.

## Why this project exists

Business intelligence tools are good at one question: *what happened?* They are much weaker at the question a business actually needs answered: *did our decision cause it, or would something similar have happened anyway?*

Retail promotions show this gap clearly. A promotion that coincides with a seasonal uptick looks like a success on any sales dashboard. Measuring true incremental lift usually takes expensive vendors, in-house data science, or live experiments. As a result, assumptions about what drives sales get repeated without being checked.

CADE shows that a lightweight version of this audit can be built from open data and open-source tools. Instead of evaluating one hypothetical at a time, it re-examines every recorded promotional decision in the dataset.

## Quick start

### Prerequisites

- Python 3.13 (the version the project was built and tested on)
- A Kaggle account, to accept the competition rules and download the data

### 1. Install

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
# .venv/bin/python -m pip install -r requirements.txt     # macOS or Linux
```

`requirements.txt` is unpinned. The dashboard's styling targets Streamlit's page structure, so if it looks wrong after a fresh install, pin the versions it was tested on:

| Package | Version | Package | Version |
|---|---|---|---|
| pandas | 3.1.0 | streamlit | 1.66.1 |
| numpy | 2.5.4 | plotly | 7.1.0 |
| scikit-learn | 1.9.1 | shap | 0.54.1 |
| xgboost | 3.4.1 | joblib | 1.6.0 |

### 2. Get the data

Accept the rules on the [competition page](https://www.kaggle.com/c/rossmann-store-sales/data), download the data, and put `train.csv` and `store.csv` in `data/raw/`. The files are git-ignored and are not redistributed with this repository.

### 3. Run the pipeline

```bash
.venv/Scripts/python run_pipeline.py
```

This trains the models (a 12-combination grid search) and writes the audit, so expect it to take several minutes. It prints row counts, the split, promo share by weekday, grid search results, test metrics and tier counts, then saves its outputs to `data/processed/` and `models/`.

### 4. Open the dashboard

Run this from the project root, so that Streamlit finds the theme and bundled fonts:

```bash
.venv/Scripts/python -m streamlit run app.py
```

The dashboard works offline. It reads only the saved results and calls no external service.

## The dashboard

Each tab is organised around a question a manager would ask. The tab names match Table 4.5 of the project report.

### Overview: did promotions work?

Opens with the chain-wide finding and a chart of actual sales against the model's no-promotion estimate. Type a store number to open its page.

![Store page](docs/images/store.png)

Each store page gives:

- a one-sentence verdict comparing the actual lift with the expected lift
- daily sales against the no-promotion estimate, with promotion periods marked and a time-window control
- the store's ADI, its tier, and how many points each input cost it
- its Decision Engine recommendation
- a table view of the underlying data

### Audit Rankings: which stores can you rely on?

Every store is plotted by expected lift against actual lift. Stores on the line delivered what the model expected. Click any point or table row to open that store. Filter by tier, and sort by ADI or by largest miss.

![Audit rankings](docs/images/rankings.png)

### Model Performance: how accurate is the model?

Test-period MAPE, RMSE and R² against the linear baseline, the inputs that drive predictions (mean |SHAP|), and a plain statement of what the numbers cannot prove.

![Model performance](docs/images/model.png)

### Query: ask about any store

Type a question and get an answer from the precomputed audit, with no model run at query time.

![Query tab](docs/images/query.png)

The parser looks for a store number and optional dates. It does not interpret free-form English beyond those patterns.

| You type | What it understands |
|---|---|
| `Did the promotion at Store 4 work in March 2015?` | Store 4, the whole of March 2015 |
| `store #12 from 2015-05-01 to 2015-06-30` | Store 12, that date range |
| `Store 4 on 2015-03-03` | Store 4, that single day |
| `Store 4` | Store 4, all audited promotion days, with a note that some were in the training period |

Answers use a fixed template. `answer(..., narrate=...)` accepts an optional function, such as an LLM call, to rephrase the result. It falls back to the template if that function fails or takes more than 5 seconds. No LLM is connected by default.

## How it works

```mermaid
flowchart LR
    A[train.csv<br/>store.csv] --> B[Clean, merge,<br/>time split]
    B --> C[Feature<br/>engineering]
    C --> D[XGBoost<br/>S-learner]
    D --> E[Counterfactual<br/>audit]
    E --> F[Assumption<br/>Deviation Index]
    F --> G[Decision<br/>Engine]
    G --> H[Query layer and<br/>dashboard]
```

Each layer's output is the next layer's input, and each can be tested on its own.

### 1. Data cleaning and splitting ([cade/data.py](cade/data.py))

| Step | Detail |
|---|---|
| Remove closed days | Sales are structurally zero; 172,817 rows |
| Remove zero-sale open days | MAPE is undefined on them |
| Fill store attributes | `CompetitionDistance` with the median; missing promo-interval fields mean "no ongoing secondary promotion" |
| Split by date | The latest 20% of dates form the test set, never a random split |
| Cap outliers | Sales above the 99th percentile of **training** dates (17,826) are capped in `SalesCapped`; raw `Sales` stays for evaluation |

This takes 1,017,209 raw rows to 844,338:

| Split | Rows | Dates |
|---|---|---|
| Fit | 579,395 | 2013-01-01 to 2014-10-02 |
| Validation (early stopping, grid search) | 89,862 | 2014-10-03 to 2015-01-23 |
| Test | 175,081 | 2015-01-24 to 2015-07-31 |

### 2. Feature engineering ([cade/features.py](cade/features.py))

The model takes 22 input columns after one-hot encoding:

| Feature | Description |
|---|---|
| `Promo` | **The decision being audited**: 1 if a promotion ran |
| `StoreType`, `Assortment` | Store category and assortment level (one-hot) |
| `StateHoliday`, `SchoolHoliday` | Holiday indicators |
| `CompetitionDistance`, `competition_open_months` | Nearest competitor's distance and months since it opened |
| `day_of_week`, `month`, `is_weekend` | Calendar signals |
| `sales_last_7d_avg` | Mean capped sales over the prior 7 calendar days, excluding today |
| `promo_last_30d_count` | Promotion days in the prior 30 calendar days, excluding today |
| `store_mean_sales`, `store_dow_mean_sales` | The store's usual sales, overall and for that weekday, from training dates only |

**How leakage is prevented:**

- Rolling windows exclude the current day.
- The sales cap and store-level means are fitted on training dates only. A test verifies that changing test-period sales leaves those features unchanged.
- `Customers` is deliberately excluded. It is only known after the day ends and is itself affected by the promotion, so it would absorb part of the effect being measured.

### 3. Sales model ([cade/model.py](cade/model.py))

The core is an **S-learner** (Künzel et al., 2019): one XGBoost regressor trained on all data, with `Promo` as an ordinary feature.

- **Grid search:** `n_estimators` {100, 300} × `max_depth` {3, 5, 7} × `learning_rate` {0.05, 0.1}, with early stopping after 20 rounds.
- **Selection:** lowest RMSE on the validation slice. The test period plays no part.
- **Winner:** depth 5, learning rate 0.05, stopping at iteration 97.
- **Training target:** capped sales. **Test target:** raw sales, so evaluation reflects real values.
- **Baseline:** linear regression on the same features, with median imputation for the rolling feature.

The final model is not refitted on the validation rows.

### 4. Counterfactual audit ([cade/audit.py](cade/audit.py))

Every store-day is scored twice, with everything except `Promo` held fixed. A worked example, Store 4 on 3 March 2015:

| Quantity | Calculation | Value |
|---|---|---|
| Prediction with promotion | model, `Promo = 1` | 10,897 |
| Prediction without promotion | model, `Promo = 0` | 7,598 |
| **Expected lift** | difference between those two | **3,299** |
| Actual sales | recorded | 11,093 |
| Recent baseline | mean sales on this store's non-promo days, prior 28 days | 8,929 |
| **Actual lift** | actual sales − baseline | **2,164** |
| **Deviation** | actual lift − expected lift | **−1,135 (−34%)** |

Note that the model's prediction for this day was within 2% of actual sales. Most of this deviation comes from the baseline, which is the subject of [How far to trust the results](#how-far-to-trust-the-results).

Rules that keep the audit honest:

- Deviation is only defined on promotion days.
- A flip the model has no evidence for is marked `flip_supported = False`. Promotions never ran on weekends, so a weekend flip to `Promo = 1` would be an extrapolation.
- Store-level results use test-period rows only, because the model was trained on the earlier rows.

### 5. Assumption Deviation Index ([cade/adi.py](cade/adi.py))

The ADI condenses a store's test-period promotion history into a 0 to 100 score, where higher means more reliable.

| Input | Weight | Definition (higher is always worse) |
|---|---|---|
| `magnitude` | 0.40 | Mean absolute deviation, relative to the baseline |
| `inconsistency` | 0.30 | Standard deviation of relative deviations |
| `low_sample` | 0.20 | `1 − min(promo days / 30, 1)` |
| `bias` | 0.10 | `\|mean deviation\| / mean \|deviation\|`: 1 means always the same direction |

Each input is clipped at its 5th and 95th percentile across stores and min-max scaled to [0, 1]. Then:

```text
ADI = 100 − 100 × Σ (weight × scaled input)
```

| Tier | ADI | Stores |
|---|---|---|
| Reliable | Above 70 | 544 |
| Mixed | Above 40, up to 70 | 445 |
| Unreliable | 40 or below | 126 |

Tiers are **relative**. Each input is scaled against all other stores, so a tier says how a store compares with its peers, not that it passed an absolute test.

### 6. Decision Engine ([cade/adi.py](cade/adi.py))

Rules are checked in this order, and the first match sets the guidance:

| Condition | Guidance |
|---|---|
| Fewer than 10 promotion days | Insufficient history; treat guidance as provisional |
| Tier = Reliable | Well-modelled and consistent; a dependable planning input |
| Tier = Unreliable, deviation negative | Underperforming expectation; review discount depth or timing |
| Tier = Unreliable, deviation positive | Outperforming unpredictably; check for other sales drivers |
| Tier = Mixed | Results are mixed; monitor the next cycles |

### 7. Query layer and dashboard ([cade/query.py](cade/query.py), [cade/summary.py](cade/summary.py), [cade/ui.py](cade/ui.py), [app.py](app.py))

`summary.py` holds the plain-language calculations, `ui.py` the design system and charts, and `app.py` the pages. The visual design takes cues from Linear, Ramp and Stripe. Inter and JetBrains Mono are bundled in `static/fonts/`, so the demo needs no internet connection.

Chart colors follow a validated palette. The blue and orange series colors pass colorblind checks. The tier colors do not fully separate red from green under deuteranopia, so tiers always also carry a shape, an icon or a text label.

## Key findings from the real data

**Promotions never run on weekends.** The promo share is 52 to 56% from Monday to Friday and exactly 0% on Saturday and Sunday. The model therefore has no evidence for a weekend promotion, and the audit flags those flips as unsupported (32% of non-promo rows).

**The first model missed the target, and diagnosis fixed it.** The first run reached a MAPE of 15.57%. Breaking the error down showed it concentrated on Sundays (55%), because only a few stores open on Sundays and the model could not tell stores apart beyond type and assortment. Adding store-level history brought it down:

| Model | Before | After |
|---|---|---|
| XGBoost MAPE | 15.57% | **10.78%** |
| XGBoost R² | 0.774 | 0.854 |
| Linear baseline MAPE | 18.08% | 13.00% |

Sunday remains the hardest day at 25%, against 10 to 13% for Monday to Saturday.

**The store's usual sales and the promotion itself dominate predictions.** By mean |SHAP|, the store's usual sales for that weekday come first (1,585) and whether a promotion is running comes second (957). No other input exceeds 375.

**Plain min-max scaling made the ADI useless.** Without clipping, a few extreme stores stretched the range and 1,044 of 1,115 stores came out Reliable. Percentile clipping restored a meaningful spread.

## How far to trust the results

Read this section before drawing conclusions from any single store.

### The estimates are not an experiment

The dataset has no randomised ground truth, so promotion effects cannot be validated directly. They rest on the S-learner assumption that the model separates the promotion's effect from everything else that happened that day. An unrecorded marketing push coinciding with a promotion would bias them. S-learners can also be biased when a treatment effect is small relative to other signals.

### The size of a store's gap depends on the baseline

Every deviation splits exactly into two parts:

```text
deviation = (sales − prediction with promo) + (prediction without promo − baseline)
             model error                       baseline mismatch
```

[analysis/baseline_sensitivity.py](analysis/baseline_sensitivity.py) measures this split on the test period:

| Measure | Value |
|---|---|
| Mean absolute deviation | 1,011 |
| Mean absolute model error | 844 |
| Mean absolute baseline mismatch | 683 |
| Correlation of store deviation with model error | 0.46 |
| Correlation of store deviation with baseline mismatch | 0.74 |

The share of stores within 10% of their expected lift changes with the baseline:

| Baseline | Stores within 10% | Median gap |
|---|---|---|
| Rolling 28-day non-promo (**used by the pipeline**) | 19.4% | +12.4% |
| Same weekday, prior 28 days | 27.5% | +9.9% |
| Same weekday, prior 56 days | 31.3% | +4.6% |
| The model's own no-promo estimate | 31.5% | +12.8% |

**What holds up:** under every baseline tested, fewer than one store in three lands within 10% of its expected lift, and the median store beats expectations.

**What does not:** the exact percentages, and individual store verdicts. Store 4 shows "28% less than expected", yet on those promotion days its sales ran slightly *above* the model's prediction. The gap comes from a baseline about 920 higher than the model's no-promotion estimate. Rankings also shift: the rank correlation of deviation size between the pipeline's baseline and the same-weekday 56-day baseline is 0.56.

Treat a store's gap as a signal to investigate, not a verdict on its promotions.

### Other limitations

- **The sample-size input is inactive on this data.** Every store has 57 to 75 test-period promotion days, above the reference of 30, so `low_sample` is 0 everywhere and no store gets the provisional guidance. ADI therefore effectively ranges from 20 to 100. Seven stores sit at the floor of 20.
- **Validation scores are slightly flattered.** Store-level means are computed from all pre-test rows, including the validation slice, which affects model selection but not the test metrics.
- **The test error assumes recent sales are known.** `sales_last_7d_avg` uses actual sales up to the previous day, so 10.78% describes next-day prediction, not a long-range forecast.
- **The flip changes only today's `Promo`.** History features stay fixed, so the audit does not model a promotion's knock-on effects on later days.
- **The Decision Engine is a fixed rule set.** It does not adapt to scenarios outside its predefined conditions. Mixed-tier guidance does not currently mention direction, although the dashboard's verdict line does.
- **The query layer only understands store and date patterns.**
- **One domain, one dataset.** Nothing here has been validated on another retailer.

## Output files

`run_pipeline.py` writes these (all git-ignored):

| File | Contents |
|---|---|
| `data/processed/audit.csv` | One row per store-day |
| `data/processed/adi.csv` | One row per store |
| `data/processed/metrics.csv` | MAPE, RMSE, R² and target check per model |
| `data/processed/shap_importance.csv` | Mean absolute SHAP value per feature |
| `models/xgboost.joblib`, `models/baseline.joblib` | Trained models |

**`audit.csv` columns**

| Column | Meaning |
|---|---|
| `Store`, `Date`, `Promo`, `is_test` | Identity, the recorded decision, and whether the row is in the test period |
| `Sales`, `SalesCapped` | Raw and capped sales |
| `pred_actual`, `pred_counterfactual` | Predictions under the recorded and the opposite decision |
| `modelled_effect` | Prediction with promo minus prediction without (the expected lift) |
| `flip_supported` | Whether the opposite decision occurred on this weekday in training |
| `baseline` | Mean capped sales on non-promo days in the prior 28 days |
| `observed_lift` | Capped sales minus baseline, on promo days only |
| `deviation`, `deviation_rel` | Observed minus expected lift, in units and as a share of the baseline |

**`adi.csv` columns:** `Store`, `n_promo_days`, `mean_deviation_rel`, `magnitude`, `inconsistency`, `low_sample`, `bias`, `adi`, `tier`, `low_sample_flag`, `direction`, `guidance`.

## Project structure

```text
├── app.py                       Streamlit dashboard: the four pages
├── run_pipeline.py              Runs the full pipeline on the real data
├── cade/
│   ├── data.py                  Load, clean, time split, outlier cap
│   ├── features.py              Engineered features and the one-hot matrix
│   ├── model.py                 Grid search, baseline, evaluation, SHAP
│   ├── audit.py                 Counterfactual flip, baseline, deviation
│   ├── adi.py                   ADI, score breakdown, Decision Engine
│   ├── summary.py               Plain-language chain and store summaries
│   ├── query.py                 Query parsing, template, narrator fallback
│   └── ui.py                    Dashboard CSS, components and Plotly charts
├── analysis/
│   └── baseline_sensitivity.py  Tests how gaps depend on the baseline
├── tests/                       Automated tests (see below)
├── docs/images/                 Dashboard screenshots
├── static/fonts/                Bundled Inter and JetBrains Mono
├── .streamlit/config.toml       Theme, fonts and static file serving
├── data/raw/                    Rossmann files (you download these)
├── data/processed/              Pipeline outputs
├── models/                      Trained models
├── CADE_Presentation.pptx       Project presentation
├── CADE_Report_235890284.pdf    Phase 1 project report
└── STATUS.md                    Build notes, decisions and open items
```

## Testing

```bash
.venv/Scripts/python -m pytest -q
```

| File | Tests | Covers |
|---|---|---|
| [tests/test_pipeline.py](tests/test_pipeline.py) | 9 | Cleaning, time split, cap fitted on training only, rolling windows, feature leakage |
| [tests/test_model_audit.py](tests/test_model_audit.py) | 9 | Metrics, recovering a known +300 lift, unsupported flips, baseline, ADI direction, Decision Engine |
| [tests/test_query.py](tests/test_query.py) | 8 | Query parsing, template answers, narrator failure and timeout fallback |
| [tests/test_summary.py](tests/test_summary.py) | 16 | Lift gap, verdict wording, chain and store summaries, ADI breakdown, chart structure |
| [tests/test_app.py](tests/test_app.py) | 8 | Every page renders, exact store lookup, unknown stores, query suggestions |

`tests/test_app.py` needs the pipeline's outputs and skips itself if they are missing. Beyond the automated tests, every view and interaction was exercised in a real browser (Microsoft Edge), which caught two bugs the tests had missed: a crash on chart clicks and a fuzzy store search that opened the wrong store.

## Differences from the phase 1 report

| Topic | Report | Implemented | Reason |
|---|---|---|---|
| Python | 3.11 | 3.13 | The version on the build machine |
| Zero-sale open days | Not mentioned | Dropped | MAPE is undefined on them |
| Outlier cap | 99th percentile | Fitted on training dates only; raw sales kept for evaluation | Prevents test outliers affecting training |
| `Customers` | Listed in the source data | Excluded | Known only after the day ends, and affected by the promotion |
| Store features | Not listed | `store_mean_sales`, `store_dow_mean_sales` added | The first model missed the target without them |
| Rolling windows | One-period shift | Calendar-based, excluding today | Stays correct for stores with gaps in their records |
| Weekend flips | Flip every store-day | Flagged as unsupported | Promotions never ran on weekends |
| Audit scope | Every store-day | Every store-day, but store scores use the test period only | In-sample deviations would be flattered |
| "Recent baseline" | Undefined | Non-promo days, prior 28 calendar days | Earlier promotions would inflate it |
| ADI orientation | Consistency and sample size as raw inputs | Inverted so higher always means worse | As written, more data would lower the score |
| ADI scaling | Plain min-max | Min-max after 5th/95th percentile clipping | Plain scaling put 94% of stores in one tier |

## Future work

1. **Adopt a same-weekday baseline.** This is the most direct fix for the sensitivity described above. It would change the ADI and tiers, so it needs a full re-run.
2. **Compare meta-learners.** Test T-learner and X-learner variants to see how sensitive the audit is to the modelling choice.
3. **Add a live data feed**, so results update as new sales and promotional data arrive.
4. **Extend the ADI** with external factors such as regional economic indicators or weather.
5. **Replace the rule-based engine** with a learned policy, once feedback on past guidance exists.
6. **Host the dashboard** and validate LLM narration against a wider set of questions.

## Tech stack

| Purpose | Tools |
|---|---|
| Data | pandas, numpy |
| Modelling | XGBoost, scikit-learn |
| Explainability | SHAP (TreeExplainer) |
| Dashboard | Streamlit, Plotly |
| Persistence | joblib |
| Testing | pytest, Streamlit AppTest |

## References

1. D. B. Rubin, "Estimating Causal Effects of Treatments in Randomized and Nonrandomized Studies," *Journal of Educational Psychology*, vol. 66, no. 5, pp. 688–701, 1974.
2. A. Abadie, A. Diamond and J. Hainmueller, "Synthetic Control Methods for Comparative Case Studies," *Journal of the American Statistical Association*, vol. 105, no. 490, pp. 493–505, 2010.
3. K. H. Brodersen et al., "Inferring Causal Impact Using Bayesian Structural Time-Series Models," *Annals of Applied Statistics*, vol. 9, no. 1, pp. 247–274, 2015.
4. A. K. Wagner et al., "Segmented Regression Analysis of Interrupted Time Series Studies in Medication Use Research," *Journal of Clinical Pharmacy and Therapeutics*, vol. 27, no. 4, pp. 299–309, 2002.
5. S. R. Künzel, J. S. Sekhon, P. J. Bickel and B. Yu, "Metalearners for Estimating Heterogeneous Treatment Effects Using Machine Learning," *PNAS*, vol. 116, no. 10, pp. 4156–4165, 2019.
6. T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," *Proc. 22nd ACM SIGKDD*, pp. 785–794, 2016.
7. S. M. Lundberg and S. I. Lee, "A Unified Approach to Interpreting Model Predictions," *NeurIPS*, vol. 30, pp. 4765–4774, 2017.

The full reference list is in the [project report](CADE_Report_235890284.pdf).

## Project details

| | |
|---|---|
| **Student** | Abhinay Reddy Vummenthala (235890284) |
| **Programme** | B.Tech, Computer Science and Engineering, academic year 2026–2027 |
| **Guide** | Dr. Yarlagadda Vishnu Srinivasa Murthy, Associate Professor, CSE Department |
| **Institution** | Manipal Institute of Technology, Bengaluru (Manipal Academy of Higher Education) |
| **Dataset** | [Rossmann Store Sales](https://www.kaggle.com/c/rossmann-store-sales), subject to Kaggle's competition rules |
