"""Create daily PSI or PM2.5 statistics from the saved regional hourly CSV."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

REGIONS = ("central", "east", "north", "south", "west")


def aggregate(dataset, hourly_rows):
    if dataset == "psi":
        names = [f"psi_{region}" for region in REGIONS]
        columns = ("date", "psi_sg_mean", "psi_sg_min", "psi_sg_max", "n_hourly_region_readings")
    else:
        names = [f"pm25_{region}_ug_m3" for region in REGIONS]
        columns = ("date", "pm25_sg_mean_ug_m3", "pm25_sg_min_ug_m3", "pm25_sg_max_ug_m3", "n_hourly_region_readings")
    by_day = defaultdict(list)
    for row in hourly_rows:
        for name in names:
            if row.get(name) not in (None, ""):
                by_day[row["date"]].append(float(row[name]))
    daily = [dict(zip(columns, (day, round(sum(values) / len(values), 3),
                                min(values), max(values), len(values))))
             for day, values in sorted(by_day.items())]
    return columns, daily


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("psi", "pm25"))
    args = parser.parse_args()
    # Reuse the master's atomic output and lock so both entry points are safe.
    import incremental_weather_air_quality as master
    module = master.fetch_psi if args.dataset == "psi" else master.fetch_pm25
    path = master.AIR / f"{args.dataset}_hourly_singapore.csv"
    with master.exclusive_run():
        rows = master.read_csv(path, module.RAW_COLUMNS)
        master.write_daily_from_hourly(args.dataset, rows)
    print(f"Updated {master.AIR / (args.dataset + '_daily_singapore.csv')}")


if __name__ == "__main__":
    main()
