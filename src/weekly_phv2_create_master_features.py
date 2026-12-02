"""Create the PHv2 Thursday-issued, weekly URTI forecasting dataset.

Each row predicts a Sunday-to-Saturday target week. Environmental information
ends on the preceding Wednesday; URTI information ends with the latest bulletin
week, which is two epidemiological weeks before the target week.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "raw-consolidated"
DAILY_MASTER_FILE = DATA_ROOT / "master_features_daily.csv"
# The combined source retains the historic records and the latest refresh.
URTI_FILE = DATA_ROOT / "cda-weekly-bulletin/urti_daily_combined.csv"
SCALAR_FEATURES = (
    "pm25_sg_mean_ug_m3",
    "psi_sg_mean",
    "air_temperature_mean_c",
    "rainfall_mean_station_total_mm",
    "relative_humidity_mean_percent",
    "wind_speed_mean_knots",
)
LAG_BANDS = (("days_1_to_3", 1, 3), ("days_4_to_7", 4, 7), ("days_8_to_14", 8, 14))
OUTPUT_COLUMNS = (
    "forecast_issue_date",
    "environment_data_cutoff_date",
    "urti_data_cutoff_date",
    "latest_reported_epi_week",
    "target_epi_week",
    "target_week_start_date",
    "target_week_end_date",
    "urti_lag_1w_avg",
    "urti_lag_2w_avg",
    "urti_lag_3w_avg",
    "urti_lag_4w_avg",
    "urti_prev_4w_mean",
    "urti_prev_4w_trend",
    *(f"{feature}_{band_name}" for feature in SCALAR_FEATURES for band_name, _, _ in LAG_BANDS),
    *(f"wind_direction_{component}_mean_{band_name}" for component in ("sin", "cos") for band_name, _, _ in LAG_BANDS),
    "target_week_public_holiday_count",
    "target_week_has_long_weekend",
    "target_urti_avg",
    "target_log_ratio_vs_prev_4w_mean",
    "target_pct_change_vs_l7d",
    "target_pct_change_vs_l28d",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--daily-master", type=Path, default=DAILY_MASTER_FILE)
    parser.add_argument("--urti", type=Path, default=URTI_FILE)
    parser.add_argument("--output", type=Path, default=DATA_ROOT / "weekly_phv2_master_features.csv")
    return parser.parse_args()


def format_number(value: float) -> str:
    """Use at most five decimal places, preserving compact CSV values."""
    return format(round(value, 5), ".5f").rstrip("0").rstrip(".")


def load_daily_master(path: Path) -> dict[date, dict[str, str]]:
    required = {"date", "is_public_holiday", "wind_direction_circular_mean_degrees", *SCALAR_FEATURES}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Daily master is missing columns: {', '.join(sorted(missing))}")
        records: dict[date, dict[str, str]] = {}
        for row_number, row in enumerate(reader, start=2):
            current_date = date.fromisoformat(row["date"])
            if current_date in records:
                raise ValueError(f"Daily master has duplicate date {current_date} on row {row_number}")
            records[current_date] = row
    return records


def load_weekly_urti(path: Path) -> dict[date, dict[str, object]]:
    required = {"Year", "week", "date", "Acute upper respiratory infections"}
    groups: dict[tuple[int, int], list[tuple[date, float]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"URTI file is missing columns: {', '.join(sorted(missing))}")
        for row_number, row in enumerate(reader, start=2):
            try:
                key = (int(row["Year"]), int(row["week"]))
                groups[key].append((date.fromisoformat(row["date"]), float(row["Acute upper respiratory infections"])))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid URTI value on row {row_number}") from exc

    records: dict[date, dict[str, object]] = {}
    all_observed_dates = [observation_date for observations in groups.values() for observation_date, _ in observations]
    first_available_date = min(all_observed_dates)
    last_available_date = max(all_observed_dates)

    for (year, week), observations in groups.items():
        dates = sorted(observation[0] for observation in observations)
        values = {observation[1] for observation in observations}
        if len(values) != 1:
            raise ValueError(f"URTI week {year}-W{week:02d} has inconsistent daily values")
        is_complete_week = len(dates) == 7 and all(
            dates[index] == dates[0] + timedelta(days=index) for index in range(7)
        )
        if not is_complete_week:
            # The source can begin/end in the middle of a reporting week.  Such
            # boundary weeks cannot be used as a lag, but do not invalidate the
            # complete weeks that follow/precede them.
            touches_source_boundary = dates[0] == first_available_date or dates[-1] == last_available_date
            if touches_source_boundary:
                continue
            raise ValueError(f"URTI week {year}-W{week:02d} does not contain seven consecutive daily rows")
        start_date = dates[0]
        if start_date.weekday() != 6:
            raise ValueError(f"URTI week {year}-W{week:02d} does not start on Sunday")
        records[start_date] = {
            "year": year,
            "week": week,
            "start_date": start_date,
            "end_date": dates[-1],
            "value": values.pop(),
        }
    return records


def values_in_band(
    daily_records: dict[date, dict[str, str]], cutoff: date, feature: str, start_lag: int, end_lag: int
) -> list[float]:
    values: list[float] = []
    for lag in range(start_lag, end_lag + 1):
        row = daily_records.get(cutoff - timedelta(days=lag - 1))
        if row and row.get(feature, ""):
            values.append(float(row[feature]))
    return values


def mean_or_blank(values: list[float]) -> str:
    return format_number(sum(values) / len(values)) if values else ""




def is_regular_clinic_day(current_date: date, daily_records: dict[date, dict[str, str]]) -> bool:
    """Return whether the day is a normal Monday-to-Friday clinic day."""
    row = daily_records.get(current_date)
    return bool(
        row
        and current_date.weekday() < 5
        and int(row["is_public_holiday"]) == 0
    )


def calculate_phv2_holiday_effects(
    daily_records: dict[date, dict[str, str]],
    issue_date: date,
    target_end: date,
) -> tuple[int, int]:
    """Return non-long-weekend holiday count and relevant-long-weekend flag.

    The look-ahead window starts on the day after the forecast issue date and
    ends on the target Saturday.  A holiday episode affects this target week
    only when its first subsequent normal clinic day falls within that window.
    Long-weekend episodes are stored only in the flag, so they are not also
    counted by the regular-holiday field.
    """
    window_start = issue_date + timedelta(days=1)
    window_dates = [
        window_start + timedelta(days=offset)
        for offset in range((target_end - window_start).days + 1)
    ]
    if any(current_date not in daily_records for current_date in window_dates):
        raise ValueError("Daily master is missing dates needed for PHv2 holiday effects")

    holiday_dates = {
        current_date
        for current_date in window_dates
        if int(daily_records[current_date]["is_public_holiday"]) == 1
    }
    assigned_holidays: set[date] = set()
    regular_holiday_effect_count = 0
    has_relevant_long_weekend = 0

    for holiday_date in sorted(holiday_dates):
        if holiday_date in assigned_holidays:
            continue

        # Include the surrounding weekend/holiday closure in the same episode.
        episode_start = holiday_date
        while (
            episode_start > window_start
            and not is_regular_clinic_day(episode_start - timedelta(days=1), daily_records)
        ):
            episode_start -= timedelta(days=1)

        episode_end = holiday_date
        while (
            episode_end < target_end
            and not is_regular_clinic_day(episode_end + timedelta(days=1), daily_records)
        ):
            episode_end += timedelta(days=1)

        assigned_holidays.update(
            current_date
            for current_date in holiday_dates
            if episode_start <= current_date <= episode_end
        )

        reopening_date = episode_end + timedelta(days=1)
        if reopening_date > target_end:
            # The deferred-attendance effect belongs to a later target week.
            continue

        if not is_regular_clinic_day(reopening_date, daily_records):
            raise ValueError("Could not identify a normal clinic day after a holiday episode")

        episode_length = (episode_end - episode_start).days + 1
        if episode_length >= 3:
            has_relevant_long_weekend = 1
        else:
            regular_holiday_effect_count += 1

    return regular_holiday_effect_count, has_relevant_long_weekend


def linear_slope(values_oldest_to_newest: list[float]) -> float:
    x_mean = (len(values_oldest_to_newest) - 1) / 2
    y_mean = sum(values_oldest_to_newest) / len(values_oldest_to_newest)
    numerator = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(values_oldest_to_newest))
    denominator = sum((index - x_mean) ** 2 for index in range(len(values_oldest_to_newest)))
    return numerator / denominator


def build_row(
    target: dict[str, object],
    weekly_urti: dict[date, dict[str, object]],
    daily_records: dict[date, dict[str, str]],
) -> dict[str, str | int] | None:
    target_start = target["start_date"]
    assert isinstance(target_start, date)
    issue_date = target_start - timedelta(days=3)  # Thursday before the target Sunday.
    environment_cutoff = issue_date - timedelta(days=1)  # Last complete environmental day: Wednesday.
    latest_urti_start = target_start - timedelta(days=14)  # Latest bulletin week is W-2.
    urti_weeks = [weekly_urti.get(latest_urti_start - timedelta(days=7 * offset)) for offset in range(4)]
    if any(week is None for week in urti_weeks):
        return None
    assert all(week is not None for week in urti_weeks)
    latest_week = urti_weeks[0]
    assert latest_week is not None
    weekly_values = [float(week["value"]) for week in urti_weeks if week is not None]
    baseline_l28 = sum(weekly_values) / len(weekly_values)
    target_value = float(target["value"])

    # Require a complete 14-day calendar window; genuine missing measurements
    # inside existing daily records remain blank in the output feature columns.
    environment_dates = [environment_cutoff - timedelta(days=offset) for offset in range(14)]
    if any(current_date not in daily_records for current_date in environment_dates):
        return None

    target_dates = [target_start + timedelta(days=offset) for offset in range(7)]
    if any(current_date not in daily_records for current_date in target_dates):
        return None

    regular_holiday_effect_count, has_relevant_long_weekend = calculate_phv2_holiday_effects(
        daily_records,
        issue_date,
        target["end_date"],
    )

    row: dict[str, str | int] = {
        "forecast_issue_date": issue_date.isoformat(),
        "environment_data_cutoff_date": environment_cutoff.isoformat(),
        "urti_data_cutoff_date": str(latest_week["end_date"]),
        "latest_reported_epi_week": f"{latest_week['year']}-W{int(latest_week['week']):02d}",
        "target_epi_week": f"{target['year']}-W{int(target['week']):02d}",
        "target_week_start_date": target_start.isoformat(),
        "target_week_end_date": str(target["end_date"]),
        "urti_lag_1w_avg": format_number(weekly_values[0]),
        "urti_lag_2w_avg": format_number(weekly_values[1]),
        "urti_lag_3w_avg": format_number(weekly_values[2]),
        "urti_lag_4w_avg": format_number(weekly_values[3]),
        "urti_prev_4w_mean": format_number(baseline_l28),
        "urti_prev_4w_trend": format_number(linear_slope(list(reversed(weekly_values)))),
        # PHv2: regular effects and long-weekend effects are mutually exclusive.
        "target_week_public_holiday_count": regular_holiday_effect_count,
        "target_week_has_long_weekend": has_relevant_long_weekend,
        "target_urti_avg": format_number(target_value),
        "target_log_ratio_vs_prev_4w_mean": format_number(math.log(target_value / baseline_l28)),
        "target_pct_change_vs_l7d": format_number((target_value / weekly_values[0] - 1) * 100),
        "target_pct_change_vs_l28d": format_number((target_value / baseline_l28 - 1) * 100),
    }

    for feature in SCALAR_FEATURES:
        for band_name, start_lag, end_lag in LAG_BANDS:
            row[f"{feature}_{band_name}"] = mean_or_blank(
                values_in_band(daily_records, environment_cutoff, feature, start_lag, end_lag)
            )

    for component, function in (("sin", math.sin), ("cos", math.cos)):
        for band_name, start_lag, end_lag in LAG_BANDS:
            directions = values_in_band(
                daily_records,
                environment_cutoff,
                "wind_direction_circular_mean_degrees",
                start_lag,
                end_lag,
            )
            transformed = [function(math.radians(direction)) for direction in directions]
            row[f"wind_direction_{component}_mean_{band_name}"] = mean_or_blank(transformed)
    return row


def main() -> None:
    args = parse_args()
    daily_records = load_daily_master(args.daily_master)
    weekly_urti = load_weekly_urti(args.urti)

    rows = []
    skipped = 0
    for _, target in sorted(weekly_urti.items()):
        row = build_row(target, weekly_urti, daily_records)
        if row is None:
            skipped += 1
        else:
            rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary_output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    temporary_output.replace(args.output)

    print(f"Wrote {len(rows):,} weekly forecasting rows to {args.output}")
    print(f"Skipped {skipped:,} weeks without sufficient prior URTI or daily-feature coverage.")
    if rows:
        print(f"Target-week range: {rows[0]['target_week_start_date']} to {rows[-1]['target_week_start_date']}")


if __name__ == "__main__":
    main()
