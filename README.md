## Forecasting URTI for Clinics in Singapore

End-to-end ML project (Group 6) for forecasting Upper Respiratory Tract Infection (URTI) case demand across clinics in Singapore.

Current focus: **local Docker**. AWS CI/CD can be added later.

## Architecture

- Interactive diagram: [`docs/architecture.html`](docs/architecture.html)
- Mermaid version: [`docs/architecture.md`](docs/architecture.md)

Open the HTML locally:

```bash
open docs/architecture.html
```

## Project Structure

```text
.
├── docs/
│   ├── architecture.html      # interactive pipeline diagram
│   └── architecture.md        # Mermaid architecture diagram
├── artifacts/                 # model + preprocessor outputs
├── notebook/data/urti.csv     # sample training data
├── src/
│   ├── components/            # ingest, transform, train
│   └── pipeline/              # prediction pipeline
├── templates/                 # Flask UI
├── app.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── setup.py
```

## Local Docker (recommended)

### 1. Build image

```bash
docker compose build
```

### 2. Train model (writes into ./artifacts)

```bash
docker compose --profile train run --rm train
```

### 3. Run Flask app

```bash
docker compose up app
```

Open: [http://localhost:8080](http://localhost:8080)  
Prediction form: [http://localhost:8080/predictdata](http://localhost:8080/predictdata)

Stop:

```bash
docker compose down
```

## Local Python (optional, without Docker)

```bash
python3 -m venv myenv
source myenv/bin/activate
pip install -r requirements.txt
python src/components/data_ingestion.py
python app.py
```

## Later: AWS CI/CD

Keep these for later configuration (not required for local Docker):

- `.github/workflows/main.yaml`
- ECR / EC2 self-hosted runner
- GitHub secrets: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `AWS_ECR_LOGIN_URI`, `ECR_REPOSITORY_NAME`
