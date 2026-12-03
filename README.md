## Forecasting URTI for Clinics in Singapore

End-to-end ML project (Group 6) for forecasting Upper Respiratory Tract Infection (URTI) case demand across clinics in Singapore.

Current focus: **local Docker** with API collection → ingestion → model select → Grafana (infra) + Evidently (ML). AWS CI/CD can be added later.

## Architecture

- Data flow diagram: [`docs/architecture.html`](docs/architecture.html) / [`docs/architecture.md`](docs/architecture.md)
- Ops stack (collect → Docker → Grafana/Evidently): [`docs/ops-architecture.md`](docs/ops-architecture.md)

## API collectors in `src/`

| Script | Role |
|--------|------|
| `fetch_pm25.py` | data.gov.sg PM2.5 API |
| `fetch_psi.py` | data.gov.sg PSI API |
| `weather_downloader.py` | data.gov.sg weather APIs |
| `incremental_weather_air_quality.py` | incremental orchestrator for all APIs |
| `aggregate_air_quality_daily.py` | hourly → daily aggregation |
| `urti_weekly_store.py` | manual URTI attendance store (not API) |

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
| http://localhost:8501 | Streamlit app (choose GBM vs LinearRegression) |
| http://localhost:8080 | Flask prediction app |
| http://localhost:3000 | Grafana (`admin` / `admin`) |
| http://localhost:9090 | Prometheus |
| http://localhost:8081 | cAdvisor |

### 3. Train the 2 models (required once for Streamlit)

```bash
docker compose --profile train-models run --rm train-models
```

Saves:
- `models/gbm_pct_target.pkl`
- `models/linear_pct_target.pkl`
- `models/model_registry.json`

Target: `target_pct_change_vs_l7d`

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
docker compose --profile monitor --profile pipeline --profile collect --profile train --profile train-models --profile scheduler down
```

## Pipeline stages (inside container or host)

```bash
python -m src.pipeline.run_local_pipeline --stage collect
python -m src.pipeline.run_local_pipeline --stage features
python -m src.pipeline.run_local_pipeline --stage train
python -m src.pipeline.run_local_pipeline --stage monitor
python -m src.pipeline.run_local_pipeline --stage all --skip-collect
```

## Monitoring roles

- **Grafana + Prometheus + cAdvisor** → Docker container CPU/memory/health
- **Evidently AI** → ML data drift / target drift reports in `reports/evidently/`

## Later: AWS CI/CD

Full console checklist: [`docs/aws-setup.md`](docs/aws-setup.md)

- `.github/workflows/main.yaml`
- ECR / EC2 self-hosted runner
- GitHub secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_ECR_LOGIN_URI`, `ECR_REPOSITORY_NAME`
- Keep `DATA_GOV_SG_API_KEY` in AWS SSM / runtime env (not in the image)
