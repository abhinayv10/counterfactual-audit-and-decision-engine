"""Run the full CADE pipeline on the real Rossmann files in data/raw/."""

from pathlib import Path

import joblib

from cade.adi import compute_adi, decide
from cade.audit import run_audit
from cade.data import build_dataset, load_raw
from cade.features import add_features, feature_matrix
from cade.model import shap_importance, train_models

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"


def main():
    train, store = load_raw()
    df = add_features(build_dataset(train, store))
    print(f"rows: raw {len(train):,} -> clean {len(df):,}; stores {df['Store'].nunique()}")
    print(f"dates: {df['Date'].min().date()} to {df['Date'].max().date()}")
    print(f"test starts {df.loc[df['is_test'], 'Date'].min().date()} ({df['is_test'].mean():.0%} of rows)")
    print("promo share by day of week (0=Mon):")
    print(df.groupby("day_of_week")["Promo"].mean().round(3).to_string())

    result = train_models(df)
    print(result["search"].head().to_string())
    print(result["metrics"].round(4).to_string())

    audit = run_audit(result["xgboost"], df)
    adi = decide(compute_adi(audit))
    print(adi["tier"].value_counts().to_string())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    audit.to_csv(OUT_DIR / "audit.csv", index=False)
    adi.to_csv(OUT_DIR / "adi.csv", index=False)
    result["metrics"].to_csv(OUT_DIR / "metrics.csv")
    shap_importance(result["xgboost"], feature_matrix(df)).to_csv(OUT_DIR / "shap_importance.csv")
    joblib.dump(result["xgboost"], MODEL_DIR / "xgboost.joblib")
    joblib.dump(result["baseline"], MODEL_DIR / "baseline.joblib")


if __name__ == "__main__":
    main()
