"""Generate the full PHV2 weekly historical master from the raw daily CSVs.

The result retains the established feature definitions and the selected L1W target.
Use the separate final-split script to select the agreed model features.
Only weeks with an observed URTI target are included; this file is a historical
training dataset and does not generate an unlabeled real-time forecast row.
"""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from datetime import date, timedelta
from pathlib import Path

import create_master_features_daily as daily
import incremental_weather_air_quality as updater
import weekly_phv2_create_master_features as weekly
from urti_weekly_store import load_weekly_urti


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW = ROOT / "data" / "raw"
DEFAULT_URTI = ROOT / "data" / "raw" / "urti-attendance" / "urti_weekly.csv"
DEFAULT_OUTPUT = ROOT / "data" / "processed-master-weekly" / "weekly_master_features.csv"
TARGET_COLUMN = "target_pct_change_vs_l7d"
OTHER_TARGET_COLUMNS = {
    "target_urti_avg", "target_log_ratio_vs_prev_4w_mean", "target_pct_change_vs_l28d"
}
OUTPUT_COLUMNS = tuple(column for column in weekly.OUTPUT_COLUMNS if column not in OTHER_TARGET_COLUMNS)

SOURCES = (
    ("air-quality/pm25_daily_singapore.csv", ("pm25_sg_mean_ug_m3",)),
    ("air-quality/psi_daily_singapore.csv", ("psi_sg_mean",)),
    ("weather/air_temperature_daily_singapore.csv", ("air_temperature_mean_c",)),
    ("weather/rainfall_daily_singapore.csv", ("rainfall_mean_station_total_mm",)),
    ("weather/relative_humidity_daily_singapore.csv", ("relative_humidity_mean_percent",)),
    ("weather/wind_speed_daily_singapore.csv", ("wind_speed_mean_knots",)),
    ("weather/wind_direction_daily_singapore.csv", ("wind_direction_circular_mean_degrees",)),
)


def load_daily_records(raw_root: Path) -> dict[date, dict[str, str]]:
    """Combine available source days without inventing measurements."""
    holiday_path = raw_root / "public-holidays" / "SingaporePublicHolidaysconsolidated.csv"
    holidays = daily.load_public_holidays(holiday_path)
    records: dict[date, dict[str, str]] = {}
    for relative_path, columns in SOURCES:
        source = raw_root / relative_path
        values_by_date = daily.load_feature_source(source, columns)
        if not values_by_date:
            raise ValueError(f"No rows in required data source: {source}")
        for day_string, values in values_by_date.items():
            day = date.fromisoformat(day_string)
            row = records.setdefault(day, {"is_public_holiday": str(int(day in holidays))})
            row.update(values)
    return records


def save_csv(output: Path, rows: list[dict]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                         dir=output.parent, suffix=".tmp", delete=False) as stream:
            temp_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, output)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--urti", type=Path, default=DEFAULT_URTI)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    # Share the same lock as the updater and URTI writer when reading inputs.
    with updater.exclusive_run():
        daily_records = load_daily_records(args.raw_root)
        weekly_urti = load_weekly_urti(args.urti)
        holidays = daily.load_public_holidays(args.raw_root / "public-holidays" / "SingaporePublicHolidaysconsolidated.csv")
    rows = []
    skipped = 0
    for _, target in sorted(weekly_urti.items()):
        # Calendar features can be known even when target-week weather is not.
        # Do not fill any environmental lookback dates with invented data.
        calendar_records = dict(daily_records)
        target_start = target["start_date"]
        for offset in range(-2, 7):
            day = target_start + timedelta(days=offset)
            calendar_records.setdefault(day, {"is_public_holiday": str(int(day in holidays))})
        row = weekly.build_row(target, weekly_urti, calendar_records)
        if row is None:
            skipped += 1
        else:
            rows.append(row)
    if not rows:
        raise ValueError("No weekly rows could be created; check input dates and coverage")
    save_csv(args.output, rows)
    print(f"Wrote {len(rows)} historical weekly rows to {args.output}")
    print(f"Skipped {skipped} weeks without required historical coverage")
    print(f"Target weeks: {rows[0]['target_week_start_date']} to {rows[-1]['target_week_start_date']}")
    print("Target values are included only for weeks already present in the URTI source.")


if __name__ == "__main__":
    main()
