"""Incrementally update the seven raw weather and air-quality datasets.

Run from the project: python scripts/incremental_weather_air_quality.py
The data.gov.sg API key is read from DATA_GOV_SG_API_KEY.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from contextlib import contextmanager
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import fetch_pm25
import fetch_psi
import weather_downloader as weather
from aggregate_air_quality_daily import aggregate

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
AIR = RAW / "air-quality"
WEATHER = RAW / "weather"
MISSING = RAW / "missing_data.csv"
REGIONS = ("central", "east", "north", "south", "west")
SINGAPORE = timezone(timedelta(hours=8))
MISSING_COLUMNS = ("date", "dataset", "reason")
WEATHER_METRICS = (
    weather.Metric("air_temperature", "air-temperature", "c"),
    weather.Metric("rainfall", "rainfall", "mm", "rainfall"),
    weather.Metric("relative_humidity", "relative-humidity", "percent"),
    weather.Metric("wind_direction", "wind-direction", "degrees", "wind_direction"),
    weather.Metric("wind_speed", "wind-speed", "knots"),
)


@contextmanager
def exclusive_run():
    """Prevent two local runs from modifying the same CSVs concurrently."""
    lock_path = RAW / ".weather_air_quality.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as stream:
        stream.seek(0)
        if not stream.read(1):
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Another weather and air-quality update is running") from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("Another weather and air-quality update is running") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def read_csv(path, expected=None, required=True):
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required existing CSV not found: {path}")
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if expected and tuple(reader.fieldnames or ()) != tuple(expected):
            raise ValueError(f"Unexpected CSV columns in {path}: {reader.fieldnames}")
        return list(reader)


def atomic_csv(path, columns, rows):
    """Replace one CSV atomically after the new contents have been flushed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                         dir=path.parent, delete=False, suffix=".tmp") as stream:
            temp_path = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def dates(rows, path):
    found = set()
    for row in rows:
        try:
            found.add(date.fromisoformat(row["date"]))
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid or missing date in {path}") from exc
    if not found:
        raise ValueError(f"No existing dates in {path}; cannot determine where to resume")
    return found


def unique_daily(rows, path):
    seen = set()
    for row in rows:
        day = row.get("date")
        if day in seen:
            raise ValueError(f"Duplicate daily date {day} in {path}")
        seen.add(day)


def missing_log():
    rows = read_csv(MISSING, MISSING_COLUMNS, required=False)
    return {(r["date"], r["dataset"]): r for r in rows}


def record_missing(log, day, dataset, reason):
    key = (day.isoformat(), dataset)
    log[key] = {"date": key[0], "dataset": dataset, "reason": reason}
    atomic_csv(MISSING, MISSING_COLUMNS, [log[k] for k in sorted(log)])


def rows_by_date(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["date"]].append(row)
    return result


def regional_completeness(dataset, rows):
    names = ([f"psi_{r}" for r in REGIONS] if dataset == "psi"
             else [f"pm25_{r}_ug_m3" for r in REGIONS])
    timestamps = {r.get("timestamp", "") for r in rows if r.get("timestamp")}
    missing = any(r.get(name) in (None, "") for r in rows for name in names)
    if len(timestamps) < 24 or missing:
        return f"Incomplete hourly regional data: {len(timestamps)} timestamps; missing region values: {'yes' if missing else 'no'}"
    return None


def write_daily_from_hourly(dataset, raw_rows):
    path = AIR / f"{dataset}_daily_singapore.csv"
    columns, rows = aggregate(dataset, raw_rows)
    if not rows:
        raise ValueError(f"Cannot build daily {dataset} with no hourly readings")
    atomic_csv(path, columns, rows)


def update_air(dataset, end, key, retries, limiter, log, bootstrap_start: date | None):
    module = fetch_pm25 if dataset == "pm25" else fetch_psi
    path = AIR / f"{dataset}_hourly_singapore.csv"
    rows = read_csv(path, module.RAW_COLUMNS, required=False)
    if rows:
        existing = dates(rows, path)
        grouped = rows_by_date(rows)
        for day in sorted(existing):
            reason = regional_completeness(dataset, grouped[day.isoformat()])
            if reason and (day.isoformat(), dataset) not in log:
                record_missing(log, day, dataset, reason)
        # Rebuild first: this also repairs an interruption after hourly data was saved.
        write_daily_from_hourly(dataset, rows)
        day = min(existing)
    else:
        if bootstrap_start is None:
            raise FileNotFoundError(
                f"Required existing CSV not found: {path}. "
                "Re-run with --bootstrap-days N for a first-time pull."
            )
        print(f"{dataset}: bootstrapping empty file from {bootstrap_start}", flush=True)
        atomic_csv(path, module.RAW_COLUMNS, [])
        rows = []
        existing = set()
        day = bootstrap_start

    while day <= end:
        if day not in existing and (day.isoformat(), dataset) not in log:
            print(f"{dataset}: fetching {day}", flush=True)
            try:
                new_rows = list(module.iter_readings_for_day(day, key, retries, limiter))
            except module.DataNotFoundError:
                record_missing(log, day, dataset, "API returned no data (404)")
                day += timedelta(days=1)
                continue
            if not new_rows:
                record_missing(log, day, dataset, "API returned no usable readings")
                day += timedelta(days=1)
                continue
            timestamps = [r.get("timestamp") for r in new_rows]
            if None in timestamps or len(timestamps) != len(set(timestamps)):
                raise ValueError(f"Invalid or duplicate {dataset} timestamps for {day}")
            rows.extend(new_rows)
            rows.sort(key=lambda r: (r["date"], r["timestamp"]))
            atomic_csv(path, module.RAW_COLUMNS, rows)
            write_daily_from_hourly(dataset, rows)
            existing.add(day)
            reason = regional_completeness(dataset, new_rows)
            if reason:
                record_missing(log, day, dataset, reason)
        day += timedelta(days=1)


def update_weather(metric, end, key, retries, limiter, log, bootstrap_start: date | None):
    path = WEATHER / f"{metric.name}_daily_singapore.csv"
    columns = weather.csv_columns(metric)
    rows = read_csv(path, columns, required=False)
    if rows:
        unique_daily(rows, path)
        existing = dates(rows, path)
        for row in rows:
            if any(row.get(c) in (None, "") for c in columns if c != "date"):
                day = date.fromisoformat(row["date"])
                if (row["date"], metric.name) not in log:
                    record_missing(log, day, metric.name, "Existing daily data has missing fields")
        day = min(existing)
    else:
        if bootstrap_start is None:
            raise FileNotFoundError(
                f"Required existing CSV not found: {path}. "
                "Re-run with --bootstrap-days N for a first-time pull."
            )
        print(f"{metric.name}: bootstrapping empty file from {bootstrap_start}", flush=True)
        atomic_csv(path, columns, [])
        rows = []
        existing = set()
        day = bootstrap_start

    while day <= end:
        if day not in existing and (day.isoformat(), metric.name) not in log:
            print(f"{metric.name}: fetching {day}", flush=True)
            try:
                values = weather.values_for_day(metric, day, key, retries, limiter)
            except weather.DataNotFoundError:
                record_missing(log, day, metric.name, "API returned no data (404)")
                day += timedelta(days=1)
                continue
            if not values:
                record_missing(log, day, metric.name, "API returned no usable readings")
                day += timedelta(days=1)
                continue
            rows.append(weather.daily_row(metric, day, values))
            rows.sort(key=lambda r: r["date"])
            atomic_csv(path, columns, rows)
            existing.add(day)
        day += timedelta(days=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--end-date", type=date.fromisoformat,
                        help="Optional last date in YYYY-MM-DD, no later than yesterday Singapore time")
    parser.add_argument(
        "--bootstrap-days",
        type=int,
        default=int(os.environ.get("COLLECT_BOOTSTRAP_DAYS", "14")),
        help="If raw CSVs are missing, fetch this many days ending at --end-date (default: 14)",
    )
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()
    yesterday = datetime.now(SINGAPORE).date() - timedelta(days=1)
    end = args.end_date or yesterday
    if end > yesterday or args.retries < 0 or args.bootstrap_days < 1:
        parser.error(
            "End date must not be later than yesterday; retries must be non-negative; "
            "bootstrap-days must be >= 1"
        )
    bootstrap_start = end - timedelta(days=args.bootstrap_days - 1)
    key = os.environ.get("DATA_GOV_SG_API_KEY")
    if not key:
        raise SystemExit("Set DATA_GOV_SG_API_KEY before running.")
    with exclusive_run():
        log = missing_log()
        # The same limiter is used by all APIs and on every pagination/retry call.
        limiter = fetch_pm25.RateLimiter(30, 12.0)
        print(
            f"Updating through {end} (Singapore time); "
            f"bootstrap_start={bootstrap_start} if raw files are empty",
            flush=True,
        )
        for dataset in ("pm25", "psi"):
            update_air(dataset, end, key, args.retries, limiter, log, bootstrap_start)
        for metric in WEATHER_METRICS:
            update_weather(metric, end, key, args.retries, limiter, log, bootstrap_start)
        if not MISSING.exists():
            atomic_csv(MISSING, MISSING_COLUMNS, [])
    print(f"Complete. Combined missing-data list: {MISSING}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Update stopped: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
