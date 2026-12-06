## Forecasting URTI for Clinics in Singapore

End-to-end ML project (Group 6) for forecasting Upper Respiratory Tract Infection (URTI) case demand across clinics in Singapore.

Current focus: **local Docker** with API collection → ingestion → model select → Grafana (infra) + Evidently (ML). AWS CI/CD can be added later.

## Architecture

- Data flow diagram: [`docs/architecture.html`](docs/architecture.html) / [`docs/architecture.md`](docs/architecture.md)
- Ops stack (collect → Docker → Grafana/Evidently): [`docs/ops-architecture.md`](docs/ops-architecture.md)

## Data collection → cleaning → features

Full sequence (weather/air **daily** API; URTI **weekly automated** from CDA PDFs, optional manual fallback): see [`docs/ops-architecture.md`](docs/ops-architecture.md).

| Step | Script | Role |
|------|--------|------|
| 1 | `incremental_weather_air_quality.py` | PM2.5 / PSI / weather pull (+ missing log) |
| 2 | `aggregate_air_quality_daily.py` | Hourly → daily (runs inside step 1) |
| 3 | `fetch_urti_bulletin.py` | **Automated** CDA weekly PDF scrape → `urti_weekly.csv` |
| 4 | `create_weekly_master_from_raw.py` | Historical labelled weekly master |
| 5 | `prepare_weekly_forecast_input.py` | Thursday forecast feature row (+ `--sync-recent` for live weeks) |

Helpers: `fetch_pm25.py`, `fetch_psi.py`, `weather_downloader.py`, `urti_weekly_store.py` (CSV validate / **optional manual** insert), `create_master_features_daily.py`, `weekly_phv2_create_master_features.py`.

URTI collect is included in `--stage collect` / Streamlit **Update** / the scheduler.

```bash
# latest 8 weeks (default) — preferred path
PYTHONPATH=src python3 src/fetch_urti_bulletin.py

# full index backfill (all listed weeks)
PYTHONPATH=src python3 src/fetch_urti_bulletin.py --max-weeks 0

# optional manual insert if a PDF cannot be scraped (week_start must be Sunday)
PYTHONPATH=src python3 src/urti_weekly_store.py \
  --year 2026 --epi-week 47 --week-start 2026-11-22 --attendance 2646
```

Optional env: `URTI_MAX_WEEKS` (default 8; `0`/`all` = all), `URTI_REFRESH=1` to re-parse known weeks.  
Note: a few older CDA PDF assets (e.g. early 2025) may return CDN **403**; newer weeks sync normally.

## Project Structure

```text
.
├── docs/
├── monitoring/
│   ├── prometheus/
│   ├── grafana/
│   └── evidently/run_evidently.py
├── reports/evidently/
├── data/raw/...
├── src/
│   ├── components/            # ingest, transform, train
│   └── pipeline/
│       ├── predict_pipeline.py
│       └── run_local_pipeline.py
├── app.py
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Local Docker stack

### 1. Env / secrets (gitignored)

```bash
cp .env.example .env
cp config/secrets.example.env config/secrets.env
# set DATA_GOV_SG_API_KEY=... in both local files
```

Never commit real keys. `.gitignore` blocks `.env`, `config/secrets.env`, and credential files.

AWS deploy steps (ECR/EC2/IAM/GitHub Secrets): [`docs/aws-setup.md`](docs/aws-setup.md)

### 2. Build + start apps + monitoring

```bash
docker compose build
docker compose up -d app streamlit prometheus cadvisor grafana
```

| URL | Purpose |
|-----|---------|
| http://localhost:8501 | Streamlit app (production **GBM** only) |
| http://localhost:8080 | Flask prediction app |
| http://localhost:3000 | Grafana |
| http://localhost:9090 | Prometheus |
| http://localhost:8081 | cAdvisor |

### 3. Train / retrain production GBM (required once for Streamlit)

```bash
# Train GBM only (writes models/gbm_pct_target.pkl + model_registry.json)
docker compose --profile train-models run --rm train-models

# Full MLOps retrain: features → GBM → Evidently
docker compose --profile retrain run --rm retrain
# or: python -m src.pipeline.run_local_pipeline --stage retrain
```

Saves:
- `models/gbm_pct_target.pkl` (production)
- `models/model_registry.json` (`production_model: GBM`)

Target: `target_pct_change_vs_l7d`

Retrain env: `RETRAIN_WITH_FEATURES=1` (default), `RETRAIN_WITH_MONITOR=1` (default).  
Collect/`Update` does **not** auto-retrain; use `--stage retrain` when needed.

### 4. Collect API data regularly

One-shot:

```bash
docker compose --profile collect run --rm collect
```

Daily scheduler (needs `DATA_GOV_SG_API_KEY` in `.env`):

```bash
docker compose --profile scheduler up -d collect-scheduler
```

Default interval is 24h (`COLLECT_INTERVAL_SECONDS=86400`).

### 5. Features + train + Evidently (skip API if offline)

```bash
docker compose --profile pipeline run --rm pipeline
docker compose --profile monitor up evidently
```

Evidently reports: http://localhost:8085

### 6. Stop

```bash
docker compose --profile monitor --profile pipeline --profile collect --profile train --profile train-models --profile retrain --profile scheduler down
```

## Pipeline stages (inside container or host)

```bash
python -m src.pipeline.run_local_pipeline --stage collect
python -m src.pipeline.run_local_pipeline --stage features
python -m src.pipeline.run_local_pipeline --stage train      # GBM only
python -m src.pipeline.run_local_pipeline --stage retrain    # features → GBM → monitor
python -m src.pipeline.run_local_pipeline --stage monitor
python -m src.pipeline.run_local_pipeline --stage all --skip-collect
```

## Monitoring roles

- **Grafana + Prometheus + cAdvisor** → Docker container CPU/memory/health
- **Evidently AI** → ML data drift / target drift reports in `reports/evidently/`

## Later: AWS CI/CD / SageMaker

- EC2 + ECR checklist: [`docs/aws-setup.md`](docs/aws-setup.md)
- **SageMaker** (custom GBM endpoint): [`docs/sagemaker-setup.md`](docs/sagemaker-setup.md)  
  Inference image: `serving/sagemaker/Dockerfile` (`/ping`, `/invocations`)
- `.github/workflows/main.yaml`
- GitHub secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_ECR_LOGIN_URI`, `ECR_REPOSITORY_NAME`
- Keep `DATA_GOV_SG_API_KEY` in AWS SSM / runtime env (not in the image)
