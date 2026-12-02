"""Download Singapore PM2.5 readings from data.gov.sg and prepare daily features.

Examples
--------
# Default: the agreed project window.
python scripts/fetch_pm25.py

# Full agreed project window.
python scripts/fetch_pm25.py --start-date 2023-11-01 --end-date 2026-10-31

# Set DATA_GOV_SG_API_KEY before running this multi-year pull.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import deque
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API_URL = "https://api-open.data.gov.sg/v2/real-time/api/pm25"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_START_DATE = date(2023, 11, 1)
DEFAULT_END_DATE = date(2026, 10, 31)
MAX_CALLS_PER_WINDOW = 30
RATE_LIMIT_WINDOW_SECONDS = 12.0
REGIONS = ("central", "east", "north", "south", "west")
RAW_COLUMNS = (
    "date",
    "timestamp",
    "pm25_central_ug_m3",
    "pm25_east_ug_m3",
    "pm25_north_ug_m3",
    "pm25_south_ug_m3",
    "pm25_west_ug_m3",
)
UNAVAILABLE_DATE_COLUMNS = ("date", "reason")
DAILY_COLUMNS = (
    "date",
    "pm25_sg_mean_ug_m3",
    "pm25_sg_min_ug_m3",
    "pm25_sg_max_ug_m3",
    "n_hourly_region_readings",
)


class DataNotFoundError(RuntimeError):
    """Raised when data.gov.sg has no PM2.5 result for a requested day."""


def parse_iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected YYYY-MM-DD.") from exc


class RateLimiter:
    """Allow at most ``max_calls`` request starts in each rolling time window."""

    def __init__(self, max_calls: int, window_seconds: float) -> None:
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.request_times: deque[float] = deque()

    def wait_for_slot(self) -> None:
        while True:
            now = time.monotonic()
            while self.request_times and now - self.request_times[0] >= self.window_seconds:
                self.request_times.popleft()

            if len(self.request_times) < self.max_calls:
                self.request_times.append(time.monotonic())
                return

            delay = self.window_seconds - (now - self.request_times[0])
            time.sleep(max(0, delay))


def get_json(
    url: str,
    params: dict[str, str],
    api_key: str | None,
    retries: int,
    rate_limiter: RateLimiter,
) -> dict[str, Any]:
    request_url = f"{url}?{urlencode(params)}"
    headers = {"Accept": "application/json", "User-Agent": "pml-group-6-pm25-downloader/1.0"}
    if api_key:
        headers["x-api-key"] = api_key

    for attempt in range(retries + 1):
        try:
            request = Request(request_url, headers=headers)
            rate_limiter.wait_for_slot()
            with urlopen(request, timeout=60) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code == 404:
                raise DataNotFoundError(f"No PM2.5 data returned for {params['date']}.") from exc
            retryable = exc.code == 429 or 500 <= exc.code < 600
            if not retryable or attempt == retries:
                raise RuntimeError(f"data.gov.sg returned HTTP {exc.code} for {request_url}") from exc
        except URLError as exc:
            if attempt == retries:
                raise RuntimeError(f"Could not reach data.gov.sg: {exc.reason}") from exc

        delay = min(60, 2**attempt)
        print(f"Request failed; retrying in {delay}s ({attempt + 1}/{retries})", file=sys.stderr)
        time.sleep(delay)

    raise AssertionError("unreachable")


def iter_readings_for_day(
    day: date, api_key: str | None, retries: int, rate_limiter: RateLimiter
) -> Iterator[dict[str, Any]]:
    """Yield every paginated PM2.5 record for one Singapore calendar day."""
    params = {"date": day.isoformat()}
    while True:
        response = get_json(API_URL, params, api_key, retries, rate_limiter)
        if response.get("code") != 0:
            raise RuntimeError(f"data.gov.sg API error for {day}: {response.get('errorMsg')}")

        data = response.get("data") or {}
        for item in data.get("items") or []:
            timestamp = item.get("timestamp")
            readings = (item.get("readings") or {}).get("pm25_one_hourly") or {}
            row = {"date": day.isoformat(), "timestamp": timestamp}
            for region in REGIONS:
                row[f"pm25_{region}_ug_m3"] = readings.get(region)
            if any(row[f"pm25_{region}_ug_m3"] is not None for region in REGIONS):
                yield row

        token = data.get("paginationToken")
        if not token:
            return
        params["paginationToken"] = token


def write_csv(path: Path, rows: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_unavailable_dates(path: Path, unavailable_dates: dict[str, str]) -> None:
    rows = [
        {"date": day, "reason": reason}
        for day, reason in sorted(unavailable_dates.items())
    ]
    write_csv(path, rows, UNAVAILABLE_DATE_COLUMNS)


def build_daily_features(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    values_by_date: dict[str, list[float]] = {}
    for row in raw_rows:
        daily_values = values_by_date.setdefault(row["date"], [])
        for region in REGIONS:
            value = row.get(f"pm25_{region}_ug_m3")
            if value not in (None, ""):
                daily_values.append(float(value))

    return [
        {
            "date": day,
            "pm25_sg_mean_ug_m3": round(sum(values) / len(values), 3),
            "pm25_sg_min_ug_m3": min(values),
            "pm25_sg_max_ug_m3": max(values),
            "n_hourly_region_readings": len(values),
        }
        for day, values in sorted(values_by_date.items())
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=parse_iso_date, default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", type=parse_iso_date, default=DEFAULT_END_DATE)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data/raw/pm25",
        help="Directory for raw and daily CSVs (default: data/raw/pm25).",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("DATA_GOV_SG_API_KEY"),
        help="data.gov.sg production API key; defaults to DATA_GOV_SG_API_KEY.",
    )
    parser.add_argument("--retries", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.start_date > args.end_date:
        raise SystemExit("--start-date must not be later than --end-date.")
    if args.retries < 0:
        raise SystemExit("--retries must be non-negative.")
    if not args.api_key:
        raise SystemExit("Set DATA_GOV_SG_API_KEY or provide --api-key before running.")

    raw_rows: list[dict[str, Any]] = []
    rate_limiter = RateLimiter(MAX_CALLS_PER_WINDOW, RATE_LIMIT_WINDOW_SECONDS)
    unavailable_path = args.output_dir / "pm25_unavailable_dates.csv"
    unavailable_dates = (
        {row["date"]: row["reason"] for row in read_csv(unavailable_path)}
        if unavailable_path.exists()
        else {}
    )
    day = args.start_date
    total_days = (args.end_date - args.start_date).days + 1
    while day <= args.end_date:
        day_string = day.isoformat()
        progress = f"{day} ({(day - args.start_date).days + 1}/{total_days})"
        if day_string in unavailable_dates:
            print(f"Skipping unavailable {progress}", file=sys.stderr)
        else:
            print(f"Fetching {progress}", file=sys.stderr)
            try:
                day_rows = list(iter_readings_for_day(day, args.api_key, args.retries, rate_limiter))
            except DataNotFoundError as exc:
                unavailable_dates[day_string] = str(exc)
                write_unavailable_dates(unavailable_path, unavailable_dates)
                print(f"Warning: {exc} Logged and continuing.", file=sys.stderr)
            else:
                raw_rows.extend(day_rows)
        day += timedelta(days=1)

    raw_rows.sort(key=lambda row: (row["date"], row["timestamp"]))
    daily_rows = build_daily_features(raw_rows)
    write_csv(args.output_dir / "pm25_hourly_singapore.csv", raw_rows, RAW_COLUMNS)
    write_csv(args.output_dir / "pm25_daily_singapore.csv", daily_rows, DAILY_COLUMNS)
    print(
        f"Wrote {len(raw_rows):,} hourly timestamps and {len(daily_rows):,} daily rows "
        f"({len(unavailable_dates)} unavailable dates logged)."
    )


if __name__ == "__main__":
    main()
