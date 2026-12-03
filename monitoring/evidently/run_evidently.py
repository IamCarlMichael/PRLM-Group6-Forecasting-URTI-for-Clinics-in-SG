"""Generate Evidently AI monitoring reports for URTI feature/target drift.

Outputs HTML reports under reports/evidently/ for local review or Grafana iframe use.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset, DataQualityPreset, TargetDriftPreset
from evidently.report import Report

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "data" / "split-data"
NOTEBOOK_DATA = ROOT / "notebook" / "data"
OUT = ROOT / "reports" / "evidently"
PREFIX = "weekly_phv2_final"
ID_COLS = ["forecast_issue_date", "target_week_start_date"]
TARGET = "target_pct_change_vs_l7d"


def resolve_split_dir() -> Path:
    if SPLIT.exists() and any(SPLIT.glob(f"{PREFIX}_train_features.csv")):
        return SPLIT
    if NOTEBOOK_DATA.exists():
        return NOTEBOOK_DATA
    raise FileNotFoundError("Split data not found in data/split-data or notebook/data")


def load_split(split_dir: Path, name: str) -> pd.DataFrame:
    feat = pd.read_csv(split_dir / f"{PREFIX}_{name}_features.csv", parse_dates=ID_COLS)
    targ = pd.read_csv(split_dir / f"{PREFIX}_{name}_targets.csv", parse_dates=ID_COLS)
    df = feat.merge(targ, on=ID_COLS, how="inner", validate="one_to_one")
    return df.sort_values("target_week_start_date").reset_index(drop=True)


def numeric_features(df: pd.DataFrame) -> list[str]:
    cols = [
        c
        for c in df.columns
        if c not in ID_COLS + [TARGET] and pd.api.types.is_numeric_dtype(df[c])
    ]
    return cols


def build_reports(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    features = numeric_features(reference)
    mapping = ColumnMapping(
        target=TARGET if TARGET in reference.columns else None,
        prediction=None,
        numerical_features=features,
        datetime_features=[c for c in ID_COLS if c in reference.columns],
    )

    data_report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
    data_report.run(reference_data=reference, current_data=current, column_mapping=mapping)
    data_path = OUT / "data_drift_report.html"
    data_report.save_html(str(data_path))

    target_path = None
    if TARGET in reference.columns and TARGET in current.columns:
        target_report = Report(metrics=[TargetDriftPreset()])
        target_report.run(
            reference_data=reference,
            current_data=current,
            column_mapping=mapping,
        )
        target_path = OUT / "target_drift_report.html"
        target_report.save_html(str(target_path))

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "n_features": len(features),
        "reports": {
            "data_drift": str(data_path.relative_to(ROOT)),
            "target_drift": str(target_path.relative_to(ROOT)) if target_path else None,
        },
    }
    (OUT / "latest_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    split_dir = resolve_split_dir()
    reference = load_split(split_dir, "train")
    # Prefer test as "current" production window; fall back to validation.
    current_name = "test"
    if not (split_dir / f"{PREFIX}_test_features.csv").exists():
        current_name = "validation"
    current = load_split(split_dir, current_name)

    # Align columns for Evidently
    shared = [c for c in reference.columns if c in current.columns]
    reference = reference[shared]
    current = current[shared]

    summary = build_reports(reference, current)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
