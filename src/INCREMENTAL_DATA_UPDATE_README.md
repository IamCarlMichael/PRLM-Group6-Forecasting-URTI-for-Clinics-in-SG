# Incremental weather and air-quality updates

From the Group Project folder in PowerShell:

```powershell
$env:DATA_GOV_SG_API_KEY = "your-api-key"
python scripts/incremental_weather_air_quality.py
```

The master script processes PM2.5, PSI, air temperature, rainfall, relative
humidity, wind direction and wind speed in sequence, through yesterday in
Singapore time. It reads the existing files under `data/raw/air-quality` and
`data/raw/weather`. The API key is never written to the CSV files.

All seven datasets share one rolling rate limit of 30 request starts per
12 seconds, including pagination and retries. The limit assumes no other
process is using the same API key concurrently.

Existing dates are not re-fetched. Missing dates between each dataset's first
recorded date and yesterday are requested unless already recorded in the
combined `data/raw/missing_data.csv`. That file has `date`, `dataset` and
`reason` columns. Empty responses, 404s, existing weather rows with missing
fields and incomplete PM2.5/PSI hourly coverage are recorded there. It does
not attempt to identify absent weather station readings: station counts vary.
If a network or server error persists after retries, the run stops without
marking that date completed, so the next run retries it.

Daily PSI and PM2.5 files are recalculated from their hourly regional data by
`aggregate_air_quality_daily.py`; an interruption after saving hourly readings
is repaired when the master runs again. Rainfall uses station totals, and wind
direction uses a circular average, as in the existing weather downloader.
The update is saved after each day, and a lock prevents concurrent runs of
these new scripts. Older standalone downloaders do not share this lock.

To regenerate either daily air-quality file without making API calls:

```powershell
python scripts/aggregate_air_quality_daily.py psi
python scripts/aggregate_air_quality_daily.py pm25
```

For a bounded update ending no later than yesterday:

```powershell
python scripts/incremental_weather_air_quality.py --end-date 2026-11-01
```

The script uses the existing `fetch_pm25.py`, `fetch_psi.py`, and
`weather_downloader.py` modules; keep those files in `scripts`. Do not run
their older command-line entry points to update production CSVs, since their
historical behaviour differs from this incremental workflow.
