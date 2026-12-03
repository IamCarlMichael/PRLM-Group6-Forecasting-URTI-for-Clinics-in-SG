# Ops Architecture: Collect → Ingest → Model → Docker Monitoring

## API data collectors under `src/`

| Script | Source | Output |
|--------|--------|--------|
| `fetch_pm25.py` | data.gov.sg PM2.5 API | `data/raw/air-quality/pm25_hourly_singapore.csv` |
| `fetch_psi.py` | data.gov.sg PSI API | `data/raw/air-quality/psi_hourly_singapore.csv` |
| `weather_downloader.py` | data.gov.sg weather APIs | `data/raw/weather/*_daily_*.csv` |
| `incremental_weather_air_quality.py` | orchestrates the above | updates raw CSVs + `missing_data.csv` |
| `aggregate_air_quality_daily.py` | local aggregation | daily PM2.5 / PSI CSVs |
| `urti_weekly_store.py` | **manual** URTI entry (not API) | `data/raw/urti-attendance/urti_weekly.csv` |

Feature builders (post-collection):

- `create_weekly_master_from_raw.py`
- `prepare_weekly_forecast_input.py`
- `weekly_phv2_create_master_features.py`
- `create_master_features_daily.py`

ML package path (existing):

- `src/components/data_ingestion.py` → transform → `model_trainer.py`
- `src/pipeline/predict_pipeline.py` + Flask `app.py`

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
| `train` | — | Profile: train only |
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
