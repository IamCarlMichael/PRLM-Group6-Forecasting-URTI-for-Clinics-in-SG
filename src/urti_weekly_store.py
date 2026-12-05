"""Read and safely add weekly URTI attendance (manual CLI or bulletin scraper)."""
from __future__ import annotations

import argparse
import csv
import math
import os
import tempfile
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FILE = ROOT / "data/raw/urti-attendance/urti_weekly.csv"
COLUMNS = ("year", "epi_week", "week_start", "week_end", "urti_attendance_daily_avg")


def parse_week_date(value: str) -> date:
    """Accept ISO dates and the day/month/year format used by the URTI CSV."""
    value = value.strip()
    try:
        return date.fromisoformat(value)
    except ValueError:
        return datetime.strptime(value, "%d/%m/%Y").date()


def load_weekly_urti(path: Path, *, allow_empty: bool = False) -> dict[date, dict]:
    if not path.exists():
        if allow_empty:
            return {}
        raise FileNotFoundError(f"URTI database not found: {path}")
    result = {}
    seen_epi = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        # Brand-new file with header only.
        if reader.fieldnames is None:
            if allow_empty:
                return {}
            raise ValueError("URTI database is empty")
        missing = set(COLUMNS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"URTI database missing columns: {', '.join(sorted(missing))}")
        for line, row in enumerate(reader, 2):
            if all(not (row.get(column) or "").strip() for column in COLUMNS):
                continue
            try:
                year, week = int(row["year"]), int(row["epi_week"])
                start, end = parse_week_date(row["week_start"]), parse_week_date(row["week_end"])
                value = float(row["urti_attendance_daily_avg"])
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"Invalid URTI entry on row {line}") from exc
            if not 1 <= week <= 53 or start.weekday() != 6 or end != start + timedelta(days=6):
                raise ValueError(f"Invalid reporting week on URTI row {line}")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"URTI attendance must be positive and finite on row {line}")
            if start in result or (year, week) in seen_epi:
                raise ValueError(f"Duplicate URTI week on row {line}")
            seen_epi.add((year, week))
            result[start] = {
                "year": year,
                "week": week,
                "start_date": start,
                "end_date": end,
                "value": value,
            }
    if not result and not allow_empty:
        raise ValueError("URTI database is empty")
    return result


def _write_weeks(path: Path, weeks: dict[date, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "year": v["year"],
            "epi_week": v["week"],
            "week_start": v["start_date"].isoformat(),
            "week_end": v["end_date"].isoformat(),
            "urti_attendance_daily_avg": format(v["value"], ".15g"),
        }
        for _, v in sorted(weeks.items())
    ]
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
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if temp and temp.exists():
            temp.unlink()


def upsert_week(
    path: Path,
    year: int,
    epi_week: int,
    week_start: date,
    attendance: float,
    *,
    allow_update: bool = True,
) -> str:
    """Insert or update one URTI week. Returns inserted|updated|unchanged."""
    import incremental_weather_air_quality as updater

    with updater.exclusive_run():
        weeks = load_weekly_urti(path, allow_empty=True)
        if week_start.weekday() != 6 or not 1 <= epi_week <= 53:
            raise ValueError("Week must begin on Sunday and epi week must be 1–53")
        if not math.isfinite(attendance) or attendance <= 0:
            raise ValueError("Attendance must be a positive, finite number")

        existing = weeks.get(week_start)
        if existing:
            if (existing["year"], existing["week"], existing["value"]) == (
                year,
                epi_week,
                attendance,
            ):
                return "unchanged"
            if existing["year"] != year or existing["week"] != epi_week:
                raise ValueError(
                    f"Conflicting epi-week identity for {week_start}; no change made"
                )
            if not allow_update:
                raise ValueError(
                    f"Conflicting attendance already exists for {week_start}; no change made"
                )
            weeks[week_start] = {
                "year": year,
                "week": epi_week,
                "start_date": week_start,
                "end_date": week_start + timedelta(days=6),
                "value": attendance,
            }
            _write_weeks(path, weeks)
            return "updated"

        if any((entry["year"], entry["week"]) == (year, epi_week) for entry in weeks.values()):
            raise ValueError(
                f"Epi week {year}-{epi_week} already exists with different dates"
            )
        weeks[week_start] = {
            "year": year,
            "week": epi_week,
            "start_date": week_start,
            "end_date": week_start + timedelta(days=6),
            "value": attendance,
        }
        _write_weeks(path, weeks)
        return "inserted"


def add_week(path: Path, year: int, epi_week: int, week_start: date, attendance: float) -> bool:
    """Insert one entry; return False for an identical existing week.

    Conflicting attendance values raise unless identical. Prefer upsert_week for
    automated bulletin sync that may revise provisional numbers.
    """
    status = upsert_week(
        path, year, epi_week, week_start, attendance, allow_update=False
    )
    return status == "inserted"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--epi-week", type=int, required=True)
    parser.add_argument("--week-start", type=date.fromisoformat, required=True)
    parser.add_argument("--attendance", type=float, required=True)
    args = parser.parse_args()
    inserted = add_week(args.file, args.year, args.epi_week, args.week_start, args.attendance)
    print("URTI week saved." if inserted else "This URTI week was already saved with the same values.")


if __name__ == "__main__":
    main()
