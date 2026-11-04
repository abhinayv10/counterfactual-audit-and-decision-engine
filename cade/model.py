"""S-learner sales model and linear baseline (report section 4.5)."""

import itertools

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import make_pipeline

from cade.data import first_test_date
from cade.features import feature_matrix

GRID = {
    "n_estimators": [100, 300],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.05, 0.1],
}
VALIDATION_FRACTION = 0.15
EARLY_STOPPING_ROUNDS = 20
MAPE_TARGET = 0.15


def split_xy(df):
    """Return train, validation and test parts as (X, y) pairs.

    Validation is the latest slice of the training dates, so early stopping and
    the grid search never see the test period. Training targets are capped sales;
    the test target is raw sales, so evaluation reflects real values.
    """
    X = feature_matrix(df)
    train = ~df["is_test"]
    cut = first_test_date(df.loc[train, "Date"], VALIDATION_FRACTION)
    fit = train & (df["Date"] < cut)
    val = train & (df["Date"] >= cut)
    test = df["is_test"]
    return (
        (X[fit], df.loc[fit, "SalesCapped"]),
        (X[val], df.loc[val, "SalesCapped"]),
        (X[test], df.loc[test, "Sales"]),
    )


def make_baseline():
    # Rolling features are NaN for a store's first days; XGBoost handles that, linear models do not.
    return make_pipeline(SimpleImputer(strategy="median"), LinearRegression())


def fit_xgboost(fit, val, grid=GRID, seed=0):
    """Grid search scored on validation RMSE. Returns the best model and the search table."""
    rows, best, best_rmse = [], None, np.inf
    keys = list(grid)
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values))
        model = xgb.XGBRegressor(
            **params,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(*fit, eval_set=[val], verbose=False)
        rmse = mean_squared_error(val[1], model.predict(val[0])) ** 0.5
        rows.append({**params, "best_iteration": model.best_iteration, "val_rmse": rmse})
        if rmse < best_rmse:
            best, best_rmse = model, rmse
    return best, pd.DataFrame(rows).sort_values("val_rmse").reset_index(drop=True)


def evaluate(model, X, y):
    pred = model.predict(X)
    return {
        "MAPE": mean_absolute_percentage_error(y, pred),
        "RMSE": mean_squared_error(y, pred) ** 0.5,
        "R2": r2_score(y, pred),
    }


def train_models(df, grid=GRID, seed=0):
    fit, val, test = split_xy(df)
    xgb_model, search = fit_xgboost(fit, val, grid, seed)
    baseline = make_baseline().fit(*fit)
    metrics = pd.DataFrame(
        {"xgboost": evaluate(xgb_model, *test), "linear_baseline": evaluate(baseline, *test)}
    ).T
    metrics["meets_mape_target"] = metrics["MAPE"] <= MAPE_TARGET
    return {"xgboost": xgb_model, "baseline": baseline, "metrics": metrics, "search": search}


def shap_importance(model, X, sample=5000, seed=0):
    import shap

    X = X.sample(min(sample, len(X)), random_state=seed)
    values = shap.TreeExplainer(model).shap_values(X)
    return pd.Series(np.abs(values).mean(axis=0), index=X.columns).sort_values(ascending=False)
