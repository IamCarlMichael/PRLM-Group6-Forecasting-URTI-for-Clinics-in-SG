"""SageMaker-compatible inference server for the production GBM.

Endpoints (SageMaker contract):
  GET  /ping         -> 200 when model is loaded
  POST /invocations  -> JSON predictions

Model artifacts are read from SAGEMAKER_MODEL_DIR (default /opt/ml/model):
  - gbm_pct_target.pkl
  - model_registry.json (optional; used for feature column order)
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request

# Allow importing the from-scratch GBM class used by the pickle.
# Works for both repo layout (serving/sagemaker/...) and container (/app/inference_app.py).
_HERE = Path(__file__).resolve().parent
ROOT = next(
    (p for p in [_HERE, *_HERE.parents] if (p / "src" / "gbm_from_scratch.py").exists()),
    Path("/app"),
)
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.gbm_from_scratch import GradientBoostingRegressor  # noqa: F401

app = Flask(__name__)

MODEL_DIR = Path(os.environ.get("SAGEMAKER_MODEL_DIR", "/opt/ml/model"))
DEFAULT_FEATURES = [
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

_model = None
_feature_cols: list[str] = list(DEFAULT_FEATURES)
_target = "target_pct_change_vs_l7d"


def load_artifacts() -> None:
    global _model, _feature_cols, _target
    registry_path = MODEL_DIR / "model_registry.json"
    model_path = MODEL_DIR / "gbm_pct_target.pkl"

    if registry_path.exists():
        registry = json.loads(registry_path.read_text())
        _feature_cols = list(registry.get("feature_cols") or DEFAULT_FEATURES)
        _target = registry.get("target") or _target
        prod = registry.get("production_model") or "GBM"
        rel = registry.get("models", {}).get(prod, {}).get("path")
        if rel:
            # Registry paths are repo-relative; on SageMaker only the basename is present.
            candidate = MODEL_DIR / Path(rel).name
            if candidate.exists():
                model_path = candidate

    if not model_path.exists():
        raise FileNotFoundError(
            f"GBM pickle not found under {MODEL_DIR}. "
            "Expected gbm_pct_target.pkl (and optional model_registry.json)."
        )
    with model_path.open("rb") as f:
        _model = pickle.load(f)


def _rows_to_matrix(payload: dict | list) -> np.ndarray:
    if isinstance(payload, dict) and "instances" in payload:
        rows = payload["instances"]
    elif isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict):
        rows = [payload]
    else:
        raise ValueError("Body must be a feature object, a list of objects, or {instances: [...]}")

    matrix = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each instance must be a JSON object of feature_name -> number")
        matrix.append([float(row[col]) for col in _feature_cols])
    return np.asarray(matrix, dtype=float)


@app.get("/ping")
def ping():
    if _model is None:
        return jsonify({"status": "error", "message": "model not loaded"}), 503
    return jsonify({"status": "ok", "model": "GBM", "target": _target}), 200


@app.post("/invocations")
def invocations():
    if _model is None:
        return jsonify({"error": "model not loaded"}), 503
    try:
        payload = request.get_json(force=True, silent=False)
        X = _rows_to_matrix(payload)
        preds = [float(v) for v in _model.predict(X)]
        return jsonify(
            {
                "predictions": preds,
                "target": _target,
                "feature_cols": _feature_cols,
            }
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": str(exc)}), 400


# Gunicorn imports this module; load artifacts at import time when the model dir exists.
if MODEL_DIR.exists():
    try:
        load_artifacts()
    except FileNotFoundError:
        # Allow image build/health without mounted artifacts; /ping will return 503.
        pass


def main() -> None:
    if _model is None:
        load_artifacts()
    # SageMaker multi-model / real-time hosts expect 8080.
    port = int(os.environ.get("SAGEMAKER_BIND_TO_PORT", os.environ.get("PORT", "8080")))
    app.run(host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
