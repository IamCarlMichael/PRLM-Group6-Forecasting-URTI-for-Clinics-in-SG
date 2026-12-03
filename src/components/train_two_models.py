"""Train two candidate models for target_pct_change_vs_l7d and save artifacts.

Models:
  1) GBM from scratch (src.gbm_from_scratch)
  2) LinearRegression (scikit-learn)

Usage:
  python -m src.components.train_two_models
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gbm_from_scratch import GradientBoostingRegressor, mae, r2_score, rmse

SPLIT = ROOT / "data" / "split-data"
NOTEBOOK_DATA = ROOT / "notebook" / "data"
MODELS = ROOT / "models"
PREFIX = "weekly_phv2_final"
ID_COLS = ["forecast_issue_date", "target_week_start_date"]
TARGET = "target_pct_change_vs_l7d"

FEATURE_COLS = [
    "urti_lag_1w_avg",
    "urti_prev_4w_mean",
    "target_week_public_holiday_count",
    "target_week_has_long_weekend",
    "pm25_sg_mean_ug_m3_days_1_to_3",
    "psi_sg_mean_days_1_to_3",
    "air_temperature_mean_c_days_1_to_3",
    "rainfall_mean_station_total_mm_days_1_to_3",
    "relative_humidity_mean_percent_days_1_to_3",
    "wind_speed_mean_knots_days_1_to_3",
    "wind_direction_sin_mean_days_1_to_3",
    "wind_direction_cos_mean_days_1_to_3",
]


def resolve_split_dir() -> Path:
    if (SPLIT / f"{PREFIX}_train_features.csv").exists():
        return SPLIT
    if (NOTEBOOK_DATA / f"{PREFIX}_train_features.csv").exists():
        return NOTEBOOK_DATA
    raise FileNotFoundError("Split data not found under data/split-data or notebook/data")


def load_split(split_dir: Path, name: str) -> pd.DataFrame:
    feat = pd.read_csv(split_dir / f"{PREFIX}_{name}_features.csv", parse_dates=ID_COLS)
    targ = pd.read_csv(split_dir / f"{PREFIX}_{name}_targets.csv", parse_dates=ID_COLS)
    df = feat.merge(targ, on=ID_COLS, how="inner", validate="one_to_one")
    return df.sort_values("target_week_start_date").reset_index(drop=True)


def metrics(y_true, y_pred) -> dict:
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def main() -> None:
    split_dir = resolve_split_dir()
    train = load_split(split_dir, "train")
    val = load_split(split_dir, "validation")
    test = load_split(split_dir, "test")

    missing = [c for c in FEATURE_COLS + [TARGET] if c not in train.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X_tr = train[FEATURE_COLS].to_numpy(float)
    y_tr = train[TARGET].to_numpy(float)
    X_va = val[FEATURE_COLS].to_numpy(float)
    y_va = val[TARGET].to_numpy(float)
    X_te = test[FEATURE_COLS].to_numpy(float)
    y_te = test[TARGET].to_numpy(float)

    MODELS.mkdir(parents=True, exist_ok=True)

    # Model 1: GBM from scratch
    gbm = GradientBoostingRegressor(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3,
        min_samples_split=6,
        min_samples_leaf=3,
        subsample=0.8,
        early_stopping_rounds=15,
        random_state=42,
    )
    gbm.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
    gbm_path = MODELS / "gbm_pct_target.pkl"
    with gbm_path.open("wb") as f:
        pickle.dump(gbm, f)

    # Model 2: Linear Regression
    linear = LinearRegression()
    linear.fit(X_tr, y_tr)
    linear_path = MODELS / "linear_pct_target.pkl"
    with linear_path.open("wb") as f:
        pickle.dump(linear, f)

    registry = {
        "target": TARGET,
        "feature_cols": FEATURE_COLS,
        "id_cols": ID_COLS,
        "models": {
            "GBM": {
                "path": str(gbm_path.relative_to(ROOT)),
                "type": "gbm_from_scratch",
                "val": metrics(y_va, gbm.predict(X_va)),
                "test": metrics(y_te, gbm.predict(X_te)),
            },
            "LinearRegression": {
                "path": str(linear_path.relative_to(ROOT)),
                "type": "sklearn_linear_regression",
                "val": metrics(y_va, linear.predict(X_va)),
                "test": metrics(y_te, linear.predict(X_te)),
            },
        },
        "reference_row": {
            col: float(train[col].iloc[-1]) if col in FEATURE_COLS else str(train[col].iloc[-1])
            for col in ID_COLS + FEATURE_COLS
        },
    }
    (MODELS / "model_registry.json").write_text(json.dumps(registry, indent=2))

    print(json.dumps(registry["models"], indent=2))
    print(f"\nSaved: {gbm_path}")
    print(f"Saved: {linear_path}")
    print(f"Saved: {MODELS / 'model_registry.json'}")


if __name__ == "__main__":
    main()
