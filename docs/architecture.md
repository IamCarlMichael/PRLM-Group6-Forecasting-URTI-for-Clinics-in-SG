# URTI Forecasting Pipeline Architecture

Interactive HTML version: [architecture.html](./architecture.html)

```mermaid
flowchart TD
  t_env[Trigger environmental update]
  t_urti[Fetch CDA URTI bulletin PDFs<br/>optional manual CLI]

  s_aq[incremental_weather_air_quality.py<br/>PM2.5 PSI hourly]
  s_wx[incremental_weather_air_quality.py<br/>five weather sets]
  s_urti[fetch_urti_bulletin.py<br/>+ urti_weekly_store.py]

  d_aq_h[raw/air-quality<br/>hourly PM2.5 PSI CSVs]
  d_miss[raw/missing_data.csv]
  d_wx[raw/weather<br/>five daily CSVs]
  d_urti[raw/urti-attendance/urti_weekly.csv]

  s_agg[aggregate_air_quality_daily.py<br/>mean min max]
  d_hol[raw/public-holidays<br/>SingaporePublicHolidays.csv]

  d_aq_d[raw/air-quality<br/>daily PM2.5 PSI CSVs]
  s_master[create_weekly_master_from_raw.py]
  s_prep[prepare_weekly_forecast_input.py]

  d_master[processed-master-weekly/<br/>weekly_master_features.csv]
  dec{Required inputs available?}
  miss_rpt[Report missing dates and fields]
  d_forecast[forecast-inputs/<br/>forecast_input_THURSDAY.csv]

  m_run[Run trained model]
  m_dash[Save prediction and update dashboard]

  t_env --> s_aq
  t_env --> s_wx
  t_urti --> s_urti

  s_aq --> d_aq_h
  s_wx --> d_miss
  s_wx --> d_wx
  s_urti --> d_urti

  d_aq_h --> s_agg --> d_aq_d

  d_aq_d --> s_master
  d_wx --> s_master
  d_urti --> s_master
  d_hol --> s_master

  d_aq_d --> s_prep
  d_wx --> s_prep
  d_urti --> s_prep
  d_hol --> s_prep

  s_master --> d_master
  s_prep --> dec
  dec -->|yes| d_forecast
  dec -->|no| miss_rpt
  d_forecast --> m_run --> m_dash
```
