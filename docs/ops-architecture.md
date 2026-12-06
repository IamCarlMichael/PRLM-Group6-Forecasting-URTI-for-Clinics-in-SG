# Ops Architecture: Collect → Ingest → Model → Docker Monitoring

## Data collection, cleaning & preparation (combined)

Weather / air quality update **daily** via API. URTI attendance is scraped
**automatically** from the public CDA weekly infectious-disease bulletin PDFs
(usually published weekly). Feature builds join whatever is already on disk under
`data/raw/`.

### Incremental update sequence

| Step | Script | Role | Cadence |
|------|--------|------|---------|
| 1 | `incremental_weather_air_quality.py` | Pull new PM2.5, PSI (hourly) + 5 weather metrics up to yesterday SG time; append raw CSVs; log gaps in `missing_data.csv` | Daily / on demand |
| 2 | `aggregate_air_quality_daily.py` | Hourly → daily mean/min/max for PM2.5 & PSI | **Called inside step 1** after each air-quality day (also runnable alone) |
| 3 | `fetch_urti_bulletin.py` | Scrape CDA year index → download PDFs → extract Acute Upper Respiratory Infections avg daily attendance → upsert `urti_weekly.csv` | Weekly (automated; also in `--stage collect`) |
| 4 | `create_weekly_master_from_raw.py` | Join raw daily env + URTI + holidays → historical `weekly_master_features.csv` (labelled weeks only) | After new URTI and/or env catch-up |
| 5 | `prepare_weekly_forecast_input.py` | Build one Thursday-issue forecast feature row when lag URTI + days 1–3 env are ready | Thursday cycle (forecast) |

Supporting helpers (used by 4–5, not separate ops steps):

- `create_master_features_daily.py` — load/clean daily sources & holiday calendar
- `weekly_phv2_create_master_features.py` — PHV2 row builder (lookbacks, holiday flags, target)

Cleaning / validation already in these scripts:

- API 404 / empty days → `data/raw/missing_data.csv` (no invented values)
- Incomplete hourly regional coverage flagged in the missing log
- Atomic CSV writes + shared file lock across updater / URTI / masters
- URTI: Sunday start, 7-day end, epi week 1–53, positive finite attendance; bulletin sync can update provisional revisions
- Forecast builder refuses to invent missing URTI weeks or env days 1–3

### Cadence diagram

```mermaid
flowchart TD
  api[data.gov.sg APIs] --> s1[1 incremental_weather_air_quality]
  s1 --> s2[2 aggregate hourly to daily]
  s2 --> raw_aq[raw air-quality daily]
  s1 --> raw_wx[raw weather daily]
  cda[CDA weekly bulletin PDFs] --> s3[3 fetch_urti_bulletin automated]
  s3 --> raw_urti[raw urti_weekly.csv]
  holidays[public holidays CSV] --> s4
  raw_aq --> s4[4 create_weekly_master_from_raw]
  raw_wx --> s4
  raw_urti --> s4
  s4 --> hist[weekly_master_features.csv historical train]
  raw_aq --> s5[5 prepare_weekly_forecast_input]
  raw_wx --> s5
  raw_urti --> s5
  holidays --> s5
  s5 --> forecast[forecast_input_THURSDAY.csv]
```

**Important:** Step 4 rebuilds the historical training table. Step 5 prepares a
live/next-week forecast row (`--sync-recent` refreshes several Thursday cycles).
Weather update (1–2) and URTI bulletin sync (3) are independent; run 4 and/or 5
only when the inputs you need are present. Manual URTI insert via
`urti_weekly_store.py` is optional fallback only.

### Collector / builder inventory

| Script | Source | Output |
|--------|--------|--------|
| `fetch_pm25.py` | data.gov.sg PM2.5 API | `data/raw/air-quality/pm25_hourly_singapore.csv` |
| `fetch_psi.py` | data.gov.sg PSI API | `data/raw/air-quality/psi_hourly_singapore.csv` |
| `weather_downloader.py` | data.gov.sg weather APIs | `data/raw/weather/*_daily_*.csv` |
| `incremental_weather_air_quality.py` | orchestrates fetch + aggregate | updates raw CSVs + `missing_data.csv` |
| `aggregate_air_quality_daily.py` | local aggregation | daily PM2.5 / PSI CSVs |
| `fetch_urti_bulletin.py` | CDA weekly bulletin PDFs (scrape) | `urti_weekly.csv` + cached PDFs under `bulletins/` |
| `urti_weekly_store.py` | validate / upsert URTI CSV rows | `data/raw/urti-attendance/urti_weekly.csv` |
| `create_weekly_master_from_raw.py` | raw join | `data/processed-master-weekly/weekly_master_features.csv` |
| `prepare_weekly_forecast_input.py` | raw join at Thursday cutoff | `data/processed-master-weekly/forecast-inputs/` |

ML package path (after features exist):

- **Production model: GBM only** — `src/components/train_production_gbm.py`
- Retrain stage: `python -m src.pipeline.run_local_pipeline --stage retrain`  
  (features → GBM → Evidently; not run on every collect/`Update`)
- Streamlit serves `models/gbm_pct_target.pkl` via `model_registry.json`
- Flask `app.py` / older `artifacts/model.pkl` path is legacy scaffolding

## Target local flow

```mermaid
flowchart LR
  api[data.gov.sg APIs] --> collect[collect service]
  urti[URTI weekly CSV] --> features[features stage]
  collect --> raw[data/raw]
  raw --> features
  features --> train[train / model select]
  train --> artifacts[artifacts model.pkl]
  artifacts --> app[Flask app :8080]
  train --> evidently[Evidently reports :8085]
  app --> prom[Prometheus]
  cadvisor[cAdvisor] --> prom
  prom --> grafana[Grafana :3000]
```

## Docker services

| Service | Port | Role |
|---------|------|------|
| `app` | 8080 | Prediction UI + `/metrics` |
| `collect` | — | Profile: API incremental pull |
| `pipeline` | — | Profile: features + train + Evidently (skip collect) |
| `train` | — | Profile: train production GBM only |
| `train-models` | — | Profile: same GBM train entrypoint |
| `retrain` | — | Profile: features → GBM → Evidently |
| `evidently` | 8085 | Profile: generate + serve HTML reports |
| `prometheus` | 9090 | Metrics scrape |
| `cadvisor` | 8081 | Container metrics |
| `grafana` | 3000 | Docker monitoring dashboard |

## Monitoring split

- **Grafana + Prometheus + cAdvisor** → Docker/infra health (CPU, memory, scrape up)
- **Evidently AI** → ML data drift / target drift HTML reports under `reports/evidently/`

## Commands

```bash
cp .env.example .env   # set DATA_GOV_SG_API_KEY

docker compose up -d app prometheus cadvisor grafana

# optional API collection
docker compose --profile collect run --rm collect

# offline-friendly: features + train + monitor using existing split data
docker compose --profile pipeline run --rm pipeline

# Evidently report server
docker compose --profile monitor up evidently
```

Open:

- App: http://localhost:8080
- Grafana: http://localhost:3000 (set `GRAFANA_ADMIN_USER` / `GRAFANA_ADMIN_PASSWORD` in `.env`)
- Evidently reports: http://localhost:8085
- Prometheus: http://localhost:9090
