"""Create the daily environmental, calendar, and URTI master dataset.

The URTI bulletin's weekly average is repeated on each date in its reporting
week. Missing source observations are retained as blank cells so imputation can
be decided later during modelling.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from datetime import date, timedelta
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "raw-consolidated"

FEATURE_SOURCES = (
    (
        DATA_ROOT / "air-quality/pm25_daily_singapore.csv",
        ("pm25_sg_mean_ug_m3", "pm25_sg_min_ug_m3", "pm25_sg_max_ug_m3"),
    ),
    (
        DATA_ROOT / "air-quality/psi_daily_singapore.csv",
        ("psi_sg_mean", "psi_sg_min", "psi_sg_max"),
    ),
    (
        DATA_ROOT / "weather/air_temperature_daily_singapore.csv",
        ("air_temperature_mean_c", "air_temperature_min_c", "air_temperature_max_c"),
    ),
    (
        DATA_ROOT / "weather/rainfall_daily_singapore.csv",
        ("rainfall_mean_station_total_mm", "rainfall_min_station_total_mm", "rainfall_max_station_total_mm"),
    ),
    (
        DATA_ROOT / "weather/relative_humidity_daily_singapore.csv",
        ("relative_humidity_mean_percent", "relative_humidity_min_percent", "relative_humidity_max_percent"),
    ),
    (
        DATA_ROOT / "weather/wind_direction_daily_singapore.csv",
        ("wind_direction_circular_mean_degrees", "wind_direction_resultant_length"),
    ),
    (
        DATA_ROOT / "weather/wind_speed_daily_singapore.csv",
        ("wind_speed_mean_knots", "wind_speed_min_knots", "wind_speed_max_knots"),
    ),
)
HOLIDAY_FILE = DATA_ROOT / "public-holidays/SingaporePublicHolidaysconsolidated.csv"
URTI_FILE = DATA_ROOT / "cda-weekly-bulletin/urti_daily_combined.csv"
URTI_COLUMN = "urti_daily_avg_attendance"
FEATURE_COLUMNS = tuple(column for _, columns in FEATURE_SOURCES for column in columns)
OUTPUT_COLUMNS = (
    "date",
    "day",
    "is_weekend",
    "is_public_holiday",
    *FEATURE_COLUMNS,
    URTI_COLUMN,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_ROOT / "master_features_daily.csv",
        help="Output CSV path (default: raw-consolidated/master_features_daily.csv).",
    )
    parser.add_argument(
        "--urti",
        type=Path,
        default=URTI_FILE,
        help="Daily URTI source CSV (default: raw-consolidated/cda-weekly-bulletin/urti_daily_combined.csv).",
    )
    return parser.parse_args()


def load_feature_source(path: Path, columns: tuple[str, ...]) -> dict[str, dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Feature source not found: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"date", *columns}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")

        records: dict[str, dict[str, str]] = {}
        for row_number, row in enumerate(reader, start=2):
            day = row["date"]
            if not day:
                raise ValueError(f"{path.name} has an empty date on row {row_number}")
            if day in records:
                raise ValueError(f"{path.name} has duplicate date {day}")
            records[day] = {
                column: clean_numeric(row[column], source_name=path.name, row_number=row_number, column=column)
                for column in columns
            }
    return records


def clean_numeric(value: str, *, source_name: str, row_number: int, column: str) -> str:
    """Keep blanks, validate numeric fields, and round only beyond five decimals."""
    value = value.strip()
    if not value:
        return ""
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"{source_name} has non-numeric {column} on row {row_number}: {value!r}") from exc
    if not number.is_finite():
        raise ValueError(f"{source_name} has non-finite {column} on row {row_number}: {value!r}")

    decimal_places = max(0, -number.as_tuple().exponent)
    if decimal_places <= 5:
        return value

    rounded = number.quantize(Decimal("0.00001"), rounding=ROUND_HALF_UP)
    return format(rounded, "f").rstrip("0").rstrip(".")


def load_public_holidays(path: Path) -> set[date]:
    if not path.exists():
        raise FileNotFoundError(f"Public-holiday source not found: {path}")
    holidays: set[date] = set()
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if "date" not in (reader.fieldnames or []):
            raise ValueError(f"{path.name} is missing the date column")
        for row_number, row in enumerate(reader, start=2):
            try:
                holiday = date.fromisoformat(row["date"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid holiday date on row {row_number}: {row['date']!r}") from exc
            holidays.add(holiday)
            # Under Singapore's Employment Act, Sunday public holidays are observed on Monday.
            if holiday.weekday() == 6:
                holidays.add(holiday + timedelta(days=1))
    return holidays


def load_urti_attendance(path: Path) -> dict[str, str]:
    """Return the bulletin's reported average attendance keyed by calendar date."""
    required = {"date", "Acute upper respiratory infections"}
    if not path.exists():
        raise FileNotFoundError(f"URTI source not found: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")

        records: dict[str, str] = {}
        for row_number, row in enumerate(reader, start=2):
            day = row["date"]
            try:
                date.fromisoformat(day)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path.name} has an invalid date on row {row_number}: {day!r}") from exc
            if day in records:
                raise ValueError(f"{path.name} has duplicate date {day}")
            records[day] = clean_numeric(
                row["Acute upper respiratory infections"],
                source_name=path.name,
                row_number=row_number,
                column="Acute upper respiratory infections",
            )
    return records


def main() -> None:
    args = parse_args()
    feature_data = {path: load_feature_source(path, columns) for path, columns in FEATURE_SOURCES}
    public_holidays = load_public_holidays(HOLIDAY_FILE)
    urti_attendance = load_urti_attendance(args.urti)
    all_dates = sorted({day for records in feature_data.values() for day in records})
    if not all_dates:
        raise SystemExit("No dates found in the feature sources.")

    output_rows = []
    for day_string in all_dates:
        current_date = date.fromisoformat(day_string)
        row: dict[str, str | int] = {
            "date": day_string,
            "day": current_date.strftime("%A"),
            "is_weekend": int(current_date.weekday() >= 5),
            "is_public_holiday": int(current_date in public_holidays),
            URTI_COLUMN: urti_attendance.get(day_string, ""),
        }
        for path, columns in FEATURE_SOURCES:
            source_row = feature_data[path].get(day_string, {})
            for column in columns:
                row[column] = source_row.get(column, "")
        output_rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary_output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(output_rows)
    temporary_output.replace(args.output)

    print(f"Wrote {len(output_rows):,} daily rows to {args.output}")
    print(f"Date range: {all_dates[0]} to {all_dates[-1]}")


if __name__ == "__main__":
    main()
