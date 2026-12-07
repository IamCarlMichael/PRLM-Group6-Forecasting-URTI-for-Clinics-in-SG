"""Train the production GBM for target_pct_change_vs_l7d and save artifacts.

Production serves GBM only. Other families stay in notebooks/report comparisons.

Protocol:
  1) Fit on train with validation early stopping → select tree count / report val+test
  2) Refit on train+validation+test with that fixed tree count (no early stopping)
     and save that model as production (typical post-selection practice).

Usage:
  python -m src.components.train_production_gbm
"""

from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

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
PRODUCTION_MODEL = "GBM"

# Selected validation config from project report (early stopping may retain fewer trees).
GBM_PARAMS = {
    "n_estimators": 150,
    "learning_rate": 0.1,
    "max_depth": 4,
    "min_samples_split": 6,
    "min_samples_leaf": 3,
    "subsample": 0.8,
    "early_stopping_rounds": 20,
    "random_state": 42,
}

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
        "RMSE": float(rmse(y_true, y_pred)),
        "MAE": float(mae(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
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

    # --- Stage 1: selection model (train fit, val early stopping) ---
    selection = GradientBoostingRegressor(**GBM_PARAMS)
    selection.fit(X_tr, y_tr, X_val=X_va, y_val=y_va)
    trees = int(
        getattr(selection, "best_iteration_", len(getattr(selection, "trees_", [])))
        or 0
    )
    if trees < 1:
        trees = len(getattr(selection, "trees_", [])) or 1

    val_metrics = metrics(y_va, selection.predict(X_va))
    test_metrics = metrics(y_te, selection.predict(X_te))

    # --- Stage 2: production refit on train + validation + test ---
    full = pd.concat([train, val, test], ignore_index=True).sort_values(
        "target_week_start_date"
    )
    X_full = full[FEATURE_COLS].to_numpy(float)
    y_full = full[TARGET].to_numpy(float)
    prod_params = {
        **{k: v for k, v in GBM_PARAMS.items() if k != "early_stopping_rounds"},
        "n_estimators": trees,
        "early_stopping_rounds": None,
    }
    gbm = GradientBoostingRegressor(**prod_params)
    gbm.fit(X_full, y_full)
    gbm_path = MODELS / "gbm_pct_target.pkl"
    with gbm_path.open("wb") as f:
        pickle.dump(gbm, f)

    registry = {
        "production_model": PRODUCTION_MODEL,
        "target": TARGET,
        "feature_cols": FEATURE_COLS,
        "id_cols": ID_COLS,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "fit_protocol": {
            "selection": "train fit + validation early stopping",
            "production_refit": "train + validation + test",
            "production_rows": int(len(full)),
            "trees_from_early_stopping": trees,
        },
        # Params actually used to build the saved production pickle.
        "gbm_params": dict(prod_params),
        # Selection-stage search / early-stopping settings (not the saved model).
        "selection_gbm_params": {**GBM_PARAMS, "trees_retained": trees},
        "models": {
            PRODUCTION_MODEL: {
                "path": str(gbm_path.relative_to(ROOT)),
                "type": "gbm_from_scratch",
                "production": True,
                "gbm_params": dict(prod_params),
                # Honest hold-out metrics from the selection-stage model (before full refit).
                "val": val_metrics,
                "test": test_metrics,
                "note": (
                    "val/test metrics are from the train-only selection model; "
                    "the saved pickle is refit on train+val+test with the selected tree count."
                ),
            }
        },
        "reference_row": {
            col: float(full[col].iloc[-1])
            if col in FEATURE_COLS
            else str(full[col].iloc[-1])
            for col in ID_COLS + FEATURE_COLS
        },
    }
    (MODELS / "model_registry.json").write_text(json.dumps(registry, indent=2))

    print(json.dumps(registry["models"], indent=2))
    print(f"\nProduction model: {PRODUCTION_MODEL}")
    print(f"Selection trees (early stopping): {trees}")
    print(f"Production refit rows: {len(full)} (train+val+test)")
    print(f"Saved: {gbm_path}")
    print(f"Saved: {MODELS / 'model_registry.json'}")


if __name__ == "__main__":
    main()
