# AWS setup (later): build image + push + run with secrets

Use this when you are ready to move from local Docker to AWS.  
**Do not put real keys in git.** Put them in AWS / GitHub Secrets / local `config/secrets.env` only.

For **SageMaker** (managed GBM endpoint / optional training job), see [`sagemaker-setup.md`](./sagemaker-setup.md).
## 1) What you need in AWS Console

Region recommendation for Singapore: **`ap-southeast-1`**.

### A. IAM user (for GitHub Actions / CLI push)

1. AWS Console → **IAM** → Users → **Create user** (e.g. `urti-cicd`)
2. Attach policies (student/demo minimum):
   - `AmazonEC2ContainerRegistryPowerUser` (push/pull ECR images)
   - optional later: `AmazonEC2FullAccess` or tighter custom policy for EC2 deploy
3. Security credentials → **Create access key** → “Command Line Interface”
4. Save:
   - `AWS_ACCESS_KEY_ID`
   - `AWS_SECRET_ACCESS_KEY`

### B. ECR repository (Docker image registry)

1. AWS Console → **ECR** → Repositories → **Create repository**
2. Name: `urti-forecasting`
3. Copy repository URI, e.g.  
   `123456789012.dkr.ecr.ap-southeast-1.amazonaws.com/urti-forecasting`

### C. EC2 instance (run containers)

1. AWS Console → **EC2** → Launch instance
2. Suggested:
   - AMI: Ubuntu 22.04
   - Type: `t3.medium` (or larger if models/monitoring are heavy)
   - Security group inbound:
     - 22 (SSH, your IP)
     - 8080 (Flask)
     - 8501 (Streamlit)
     - 3000 (Grafana, optional)
     - 8085 (Evidently, optional)
3. Install Docker on the instance (see README Docker EC2 section)
4. Optional: register this EC2 as a **GitHub self-hosted runner** for CD

### D. Store the data.gov.sg API key in AWS (recommended)

Do **not** bake the API key into the Docker image.

Option 1 — **SSM Parameter Store** (simple):
1. AWS Console → **Systems Manager** → Parameter Store → Create parameter
2. Name: `/urti/DATA_GOV_SG_API_KEY`
3. Type: SecureString
4. Value: your data.gov.sg key

Option 2 — **Secrets Manager**:
1. Secrets Manager → Store a new secret → other type
2. Key/value: `DATA_GOV_SG_API_KEY=...`

On EC2/runtime, inject as env var:

```bash
export DATA_GOV_SG_API_KEY="$(aws ssm get-parameter \
  --name /urti/DATA_GOV_SG_API_KEY \
  --with-decryption \
  --query Parameter.Value \
  --output text)"
```

## 2) GitHub Secrets (for CI/CD image push)

Repo → Settings → Secrets and variables → Actions → New repository secret:

| Secret | Example |
|--------|---------|
| `AWS_ACCESS_KEY_ID` | from IAM |
| `AWS_SECRET_ACCESS_KEY` | from IAM |
| `AWS_REGION` | `ap-southeast-1` |
| `ECR_REPOSITORY_NAME` | `urti-forecasting` |
| `AWS_ECR_LOGIN_URI` | `123456789012.dkr.ecr.ap-southeast-1.amazonaws.com` |

Your workflow `.github/workflows/main.yaml` already expects these names.

## 3) Local secret files (gitignored)

```bash
cp config/secrets.example.env config/secrets.env
cp .env.example .env
# edit both with real DATA_GOV_SG_API_KEY
```

Docker Compose reads root `.env` automatically.  
`config/secrets.env` is for local scripts / documentation of AWS placeholders.

## 4) Manual build + push to ECR (from your laptop)

```bash
# login
aws configure   # paste Access Key, Secret, region ap-southeast-1

ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
REGION=ap-southeast-1
REPO=urti-forecasting
URI="$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/$REPO"

aws ecr create-repository --repository-name "$REPO" --region "$REGION" || true
aws ecr get-login-password --region "$REGION" \
  | docker login --username AWS --password-stdin "$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com"

# IMPORTANT: do not pass secrets as build-args into the image
docker build -t "$REPO:latest" .
docker tag "$REPO:latest" "$URI:latest"
docker push "$URI:latest"
```

## 5) Run on EC2 (runtime secret injection)

```bash
docker pull "$URI:latest"

docker run -d --name urti-streamlit -p 8501:8501 \
  -e DATA_GOV_SG_API_KEY="$DATA_GOV_SG_API_KEY" \
  "$URI:latest" \
  streamlit run streamlit_app.py --server.port=8501 --server.address=0.0.0.0
```

## 6) Safety checklist

- [ ] `.env` and `config/secrets.env` are gitignored
- [ ] No API keys in Dockerfile / image layers
- [ ] AWS keys only in IAM + GitHub Secrets / local aws configure
- [ ] data.gov.sg key only in SSM/Secrets Manager or runtime env
- [ ] ECR repo + EC2 security group ports opened intentionally

## 7) Suggested order when you are ready

1. Create IAM user + access keys  
2. Create ECR repo  
3. Push one local image manually  
4. Launch EC2 + Docker  
5. Put `DATA_GOV_SG_API_KEY` in SSM  
6. Enable GitHub Actions secrets and push to `main`
