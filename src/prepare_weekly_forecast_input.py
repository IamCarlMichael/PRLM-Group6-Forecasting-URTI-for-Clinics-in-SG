"""Build a Thursday-cycle model input using data available at its cutoff."""
from __future__ import annotations

import argparse
import csv
import math
import os
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import incremental_weather_air_quality as updater
import create_master_features_daily as daily_master
import weekly_phv2_create_master_features as weekly
from create_weekly_master_from_raw import DEFAULT_RAW, load_daily_records
from urti_weekly_store import DEFAULT_FILE, load_weekly_urti

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "processed-master-weekly" / "forecast-inputs"
SG = timezone(timedelta(hours=8))
FEATURES = (
    "urti_lag_1w_avg", "urti_prev_4w_mean",
    "target_week_public_holiday_count", "target_week_has_long_weekend",
    "pm25_sg_mean_ug_m3_days_1_to_3",
    "psi_sg_mean_days_1_to_3", "air_temperature_mean_c_days_1_to_3",
    "rainfall_mean_station_total_mm_days_1_to_3", "relative_humidity_mean_percent_days_1_to_3",
    "wind_speed_mean_knots_days_1_to_3", "wind_direction_sin_mean_days_1_to_3",
    "wind_direction_cos_mean_days_1_to_3",
)
IDENTIFIERS = ("forecast_issue_date", "target_week_start_date")


def build_forecast(issue_date, urti, daily, holidays, holiday_years):
    if issue_date.weekday() != 3:
        raise ValueError("Forecast issue date must be a Thursday")
    cutoff = issue_date - timedelta(days=1)
    target_start = issue_date + timedelta(days=3)
    target_end = target_start + timedelta(days=6)
    latest_start = target_start - timedelta(days=14)
    expected_weeks = [latest_start - timedelta(days=7 * i) for i in range(4)]
    missing = [f"URTI week {start} to {start + timedelta(days=6)}"
               for start in expected_weeks if start not in urti]
    calendar_dates = [issue_date + timedelta(days=offset)
                      for offset in range(1, (target_end - issue_date).days + 1)]
    missing_years = sorted({day.year for day in calendar_dates} - holiday_years)
    if missing_years:
        missing.append("Public-holiday calendar has no records for year(s): "
                       + ", ".join(map(str, missing_years)))
    for feature in (*weekly.SCALAR_FEATURES, "wind_direction_circular_mean_degrees"):
        for offset in range(3):
            day = cutoff - timedelta(days=offset)
            row = daily.get(day)
            if not row or row.get(feature) in (None, ""):
                missing.append(f"{feature} on {day}")
            else:
                try:
                    value = float(row[feature])
                    if not math.isfinite(value):
                        raise ValueError("non-finite")
                except (TypeError, ValueError):
                    missing.append(f"{feature} on {day} (invalid value)")
    if missing:
        raise ValueError("Forecast inputs are not ready:\n- " + "\n- ".join(missing))

    values = [float(urti[day]["value"]) for day in expected_weeks]
    result = {"forecast_issue_date": issue_date.isoformat(),
              "target_week_start_date": target_start.isoformat(),
              "urti_lag_1w_avg": weekly.format_number(values[0]),
              "urti_prev_4w_mean": weekly.format_number(sum(values) / 4)}
    # PHV2 uses the same holiday and observed-holiday rules as the historical
    # weekly master. Future calendar dates do not require future weather rows.
    calendar = {day: {"is_public_holiday": str(int(day in holidays))}
                for day in calendar_dates}
    holiday_count, long_weekend = weekly.calculate_phv2_holiday_effects(
        calendar, issue_date, target_end
    )
    result["target_week_public_holiday_count"] = holiday_count
    result["target_week_has_long_weekend"] = long_weekend
    for feature in weekly.SCALAR_FEATURES:
        values_in_band = weekly.values_in_band(daily, cutoff, feature, 1, 3)
        result[f"{feature}_days_1_to_3"] = weekly.mean_or_blank(values_in_band)
    directions = weekly.values_in_band(daily, cutoff, "wind_direction_circular_mean_degrees", 1, 3)
    for component, function in (("sin", math.sin), ("cos", math.cos)):
        result[f"wind_direction_{component}_mean_days_1_to_3"] = weekly.mean_or_blank(
            [function(math.radians(value)) for value in directions])
    return result


def issue_thursday_for(requested: date) -> date:
    """Map a calendar day to its PHV2 Thursday issue date."""
    return requested - timedelta(days=(requested.weekday() - 3) % 7)


def _load_inputs(raw_root: Path, urti_path: Path):
    urti = load_weekly_urti(urti_path)
    daily = load_daily_records(raw_root)
    holiday_path = raw_root / "public-holidays" / "SingaporePublicHolidaysconsolidated.csv"
    holidays = daily_master.load_public_holidays(holiday_path)
    with holiday_path.open(newline="", encoding="utf-8-sig") as stream:
        holiday_years = {
            date.fromisoformat(row["date"]).year
            for row in csv.DictReader(stream)
            if row.get("date")
        }
    return urti, daily, holidays, holiday_years


def save_forecast_row(path: Path, result: dict, *, overwrite: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Forecast input already exists: {path}; pass --overwrite or choose another --output"
        )
    temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=IDENTIFIERS + FEATURES)
            writer.writeheader()
            writer.writerow(result)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def sync_recent_forecast_inputs(
    *,
    as_of: date | None = None,
    raw_root: Path = DEFAULT_RAW,
    urti_path: Path = DEFAULT_FILE,
    output_dir: Path = OUTPUT_DIR,
    max_issues: int = 8,
    overwrite: bool = True,
) -> dict:
    """Build/refresh recent Thursday forecast-input CSVs for Streamlit live weeks.

    Tries the current/most recent Thursday cycle and prior weeks so the UI can
    show targets after the frozen train/val/test split (e.g. after W47 bulletin).
    """
    today = datetime.now(SG).date()
    requested = as_of or today
    if requested > today:
        raise ValueError("Request date cannot be in the future")

    latest_issue = issue_thursday_for(requested)
    # Outside Thu–Sat the "current" cycle is closed for ops, but we still refresh
    # that Thursday's row so Sunday demos can show the latest live week.
    issues = [latest_issue - timedelta(days=7 * i) for i in range(max_issues)]

    with updater.exclusive_run():
        urti, daily, holidays, holiday_years = _load_inputs(raw_root, urti_path)

    saved: list[str] = []
    skipped: list[str] = []
    for issue in issues:
        path = output_dir / f"forecast_input_{issue.isoformat()}.csv"
        try:
            result = build_forecast(issue, urti, daily, holidays, holiday_years)
            save_forecast_row(path, result, overwrite=overwrite)
            saved.append(
                f"{issue} → target {result['target_week_start_date']} ({path.name})"
            )
        except ValueError as exc:
            skipped.append(f"{issue}: {exc}")

    return {"saved": saved, "skipped": skipped, "latest_issue": latest_issue.isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=date.fromisoformat,
                        help="Request date (YYYY-MM-DD), for historical checks; defaults to today in Singapore")
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--urti", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--output", type=Path, help="Output CSV; defaults to forecast-inputs/forecast_input_THURSDAY.csv")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing forecast_input_*.csv for this issue Thursday",
    )
    parser.add_argument(
        "--allow-closed",
        action="store_true",
        help="Allow building outside Thu–Sat (still uses that week's Thursday issue date)",
    )
    parser.add_argument(
        "--sync-recent",
        action="store_true",
        help="Refresh up to --max-issues recent Thursday forecast-input CSVs for Streamlit",
    )
    parser.add_argument("--max-issues", type=int, default=8)
    args = parser.parse_args()
    today = datetime.now(SG).date()
    requested = args.as_of or today
    if requested > today:
        parser.error("Request date cannot be in the future")

    if args.sync_recent:
        summary = sync_recent_forecast_inputs(
            as_of=requested,
            raw_root=args.raw_root,
            urti_path=args.urti,
            max_issues=args.max_issues,
            overwrite=True,
        )
        print(
            f"Live forecast sync: saved={len(summary['saved'])} "
            f"skipped={len(summary['skipped'])} latest_issue={summary['latest_issue']}"
        )
        for line in summary["saved"]:
            print(f"  saved: {line}")
        for line in summary["skipped"][-10:]:
            print(f"  skipped: {line}")
        if not summary["saved"]:
            raise SystemExit(
                "No live forecast rows could be built. "
                "Check URTI weeks, weather days 1–3, and public-holidays CSV."
            )
        return

    issue = issue_thursday_for(requested)
    if requested > issue + timedelta(days=2) and not args.allow_closed:
        parser.error(
            "The latest Thursday cycle is closed; forecast requests are supported "
            "Thursday to Saturday (or pass --allow-closed / --sync-recent)"
        )
    path = args.output or OUTPUT_DIR / f"forecast_input_{issue.isoformat()}.csv"
    # The updater and manual URTI writer take this same lock, preventing mixed snapshots.
    with updater.exclusive_run():
        urti, daily, holidays, holiday_years = _load_inputs(args.raw_root, args.urti)
        result = build_forecast(issue, urti, daily, holidays, holiday_years)
    save_forecast_row(path, result, overwrite=args.overwrite)
    print(f"Forecast issue date: {issue}")
    print(f"Weather cutoff: {issue - timedelta(days=1)}")
    print(f"Latest URTI week ends: {issue - timedelta(days=5)}")
    print(f"Target week: {issue + timedelta(days=3)} to {issue + timedelta(days=9)}")
    print(f"Saved model input: {path}")
    print("This prepares features only; it does not run or save a model prediction.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
