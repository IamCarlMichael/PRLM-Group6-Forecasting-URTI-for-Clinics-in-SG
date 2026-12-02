"""Shared implementation for the five NEA station-weather downloaders."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BASE_URL = "https://api-open.data.gov.sg/v2/real-time/api"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_START = date(2023, 11, 1)
DEFAULT_END = date(2026, 10, 31)
MAX_CALLS, WINDOW_SECONDS = 30, 12.0


@dataclass(frozen=True)
class Metric:
    name: str
    endpoint: str
    unit: str
    aggregation: str = "linear"


class DataNotFoundError(RuntimeError):
    pass


class RateLimiter:
    def __init__(self) -> None:
        self.request_times: deque[float] = deque()

    def wait_for_slot(self) -> None:
        while True:
            now = time.monotonic()
            while self.request_times and now - self.request_times[0] >= WINDOW_SECONDS:
                self.request_times.popleft()
            if len(self.request_times) < MAX_CALLS:
                self.request_times.append(time.monotonic())
                return
            time.sleep(max(0, WINDOW_SECONDS - (now - self.request_times[0])))


def parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected YYYY-MM-DD.") from exc


def request_json(metric: Metric, params: dict[str, str], api_key: str | None, retries: int, limiter: RateLimiter) -> dict[str, Any]:
    url = f"{BASE_URL}/{metric.endpoint}?{urlencode(params)}"
    headers = {"Accept": "application/json", "User-Agent": f"pml-group-6-{metric.name}-downloader/1.0"}
    if api_key:
        headers["x-api-key"] = api_key
    for attempt in range(retries + 1):
        try:
            limiter.wait_for_slot()
            with urlopen(Request(url, headers=headers), timeout=60) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code == 404:
                raise DataNotFoundError(f"No {metric.name} data returned for {params['date']}.") from exc
            if not (exc.code == 429 or 500 <= exc.code < 600) or attempt == retries:
                raise RuntimeError(f"data.gov.sg returned HTTP {exc.code} for {url}") from exc
        except URLError as exc:
            if attempt == retries:
                raise RuntimeError(f"Could not reach data.gov.sg: {exc.reason}") from exc
        delay = min(60, 2**attempt)
        print(f"Request failed; retrying in {delay}s ({attempt + 1}/{retries})", file=sys.stderr)
        time.sleep(delay)
    raise AssertionError("unreachable")


def values_for_day(metric: Metric, day: date, api_key: str | None, retries: int, limiter: RateLimiter) -> list[tuple[str, float]]:
    """Return (station id, value) pairs across every timestamp for one day."""
    values: list[tuple[str, float]] = []
    params = {"date": day.isoformat()}
    while True:
        payload = request_json(metric, params, api_key, retries, limiter)
        if payload.get("code") != 0:
            raise RuntimeError(f"data.gov.sg API error for {day}: {payload.get('errorMsg')}")
        data = payload.get("data") or {}
        for reading in data.get("readings") or []:
            for observation in reading.get("data") or []:
                value = observation.get("value")
                station_id = observation.get("stationId")
                if station_id is not None and value is not None:
                    values.append((str(station_id), float(value)))
        token = data.get("paginationToken")
        if not token:
            return values
        params["paginationToken"] = token


def daily_row(metric: Metric, day: date, station_values: list[tuple[str, float]]) -> dict[str, Any]:
    if not station_values:
        return {"date": day.isoformat(), "n_station_readings": 0}
    values = [value for _, value in station_values]
    if metric.aggregation == "wind_direction":
        sin_mean = sum(math.sin(math.radians(value)) for value in values) / len(values)
        cos_mean = sum(math.cos(math.radians(value)) for value in values) / len(values)
        return {
            "date": day.isoformat(),
            "wind_direction_circular_mean_degrees": round(math.degrees(math.atan2(sin_mean, cos_mean)) % 360, 3),
            "wind_direction_resultant_length": round(math.hypot(sin_mean, cos_mean), 5),
            "n_station_readings": len(values),
        }
    if metric.aggregation == "rainfall":
        totals: dict[str, float] = {}
        for station_id, value in station_values:
            totals[station_id] = totals.get(station_id, 0.0) + value
        station_totals = list(totals.values())
        return {
            "date": day.isoformat(),
            "rainfall_mean_station_total_mm": round(sum(station_totals) / len(station_totals), 3),
            "rainfall_min_station_total_mm": min(station_totals),
            "rainfall_max_station_total_mm": max(station_totals),
            "n_stations": len(station_totals),
            "n_station_readings": len(values),
        }
    return {
        "date": day.isoformat(),
        f"{metric.name}_mean_{metric.unit}": round(sum(values) / len(values), 3),
        f"{metric.name}_min_{metric.unit}": min(values),
        f"{metric.name}_max_{metric.unit}": max(values),
        "n_station_readings": len(values),
    }


def csv_columns(metric: Metric) -> tuple[str, ...]:
    if metric.aggregation == "wind_direction":
        return ("date", "wind_direction_circular_mean_degrees", "wind_direction_resultant_length", "n_station_readings")
    if metric.aggregation == "rainfall":
        return ("date", "rainfall_mean_station_total_mm", "rainfall_min_station_total_mm", "rainfall_max_station_total_mm", "n_stations", "n_station_readings")
    return ("date", f"{metric.name}_mean_{metric.unit}", f"{metric.name}_min_{metric.unit}", f"{metric.name}_max_{metric.unit}", "n_station_readings")


def write_csv(path: Path, rows: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_recorded_dates(path: Path) -> set[str]:
    """Return dates already persisted in a CSV, or an empty set when absent."""
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["date"] for row in csv.DictReader(stream) if row.get("date")}


def append_csv_row(path: Path, row: dict[str, Any], columns: tuple[str, ...]) -> None:
    """Persist a completed day immediately, so an interrupted run can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def run(metric: Metric) -> None:
    parser = argparse.ArgumentParser(description=f"Download daily Singapore {metric.name} features from data.gov.sg.")
    parser.add_argument("--start-date", type=parse_date, default=DEFAULT_START)
    parser.add_argument("--end-date", type=parse_date, default=DEFAULT_END)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/raw/weather")
    parser.add_argument("--api-key", default=os.getenv("DATA_GOV_SG_API_KEY"))
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()
    if args.start_date > args.end_date:
        raise SystemExit("--start-date must not be later than --end-date.")
    if not args.api_key:
        raise SystemExit("Set DATA_GOV_SG_API_KEY or provide --api-key before running.")

    limiter = RateLimiter()
    output_path = args.output_dir / f"{metric.name}_daily_singapore.csv"
    unavailable_path = args.output_dir / f"{metric.name}_unavailable_dates.csv"
    completed_dates = read_recorded_dates(output_path)
    unavailable_dates = read_recorded_dates(unavailable_path)
    day, total = args.start_date, (args.end_date - args.start_date).days + 1
    while day <= args.end_date:
        day_string = day.isoformat()
        progress = f"{day} ({(day - args.start_date).days + 1}/{total})"
        if day_string in completed_dates:
            print(f"Skipping completed {metric.name} {progress}", file=sys.stderr)
        elif day_string in unavailable_dates:
            print(f"Skipping unavailable {metric.name} {progress}", file=sys.stderr)
        else:
            print(f"Fetching {metric.name} {progress}", file=sys.stderr)
            try:
                row = daily_row(metric, day, values_for_day(metric, day, args.api_key, args.retries, limiter))
            except DataNotFoundError as exc:
                append_csv_row(
                    unavailable_path,
                    {"date": day_string, "reason": str(exc)},
                    ("date", "reason"),
                )
                unavailable_dates.add(day_string)
                print(f"Warning: {exc} Logged and continuing.", file=sys.stderr)
            else:
                append_csv_row(output_path, row, csv_columns(metric))
                completed_dates.add(day_string)
                print(f"Saved {metric.name} {day}", file=sys.stderr)
        day += timedelta(days=1)

    print(
        f"{metric.name} complete: {len(completed_dates):,} saved daily rows; "
        f"{len(unavailable_dates)} unavailable dates logged."
    )
