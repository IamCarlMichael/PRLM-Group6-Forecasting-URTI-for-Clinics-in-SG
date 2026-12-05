# SageMaker setup (custom production GBM)

Use this when you want **managed train/serve on AWS SageMaker**.  
Local Docker + EC2 (see [`aws-setup.md`](./aws-setup.md)) remains valid for the course; SageMaker is optional.

Region: **`ap-southeast-1`**.

Production model: **GBM only** (`models/gbm_pct_target.pkl`).

---

## Architecture (recommended)

```text
CDA + data.gov.sg collect  -->  S3 (features / raw)     [keep collect on EC2/cron]
                                      |
                               SageMaker Training Job   (optional retrain)
                                      |
                               S3 model artifact
                                      |
                               SageMaker Endpoint       (GBM /ping + /invocations)
                                      |
                               Streamlit / API clients
```

Keep **weekly collect** on EC2/scheduler. Use SageMaker for **inference** first, then optional **training**.

---

## 1) AWS prerequisites

1. S3 bucket, e.g. `s3://urti-forecasting-<account-id>/`
2. ECR repo, e.g. `urti-gbm-inference`
3. IAM execution role for SageMaker with at least:
   - `AmazonSageMakerFullAccess` (demo) **or** tighter S3 + ECR + CloudWatch
   - Trust policy allowing `sagemaker.amazonaws.com`
4. Do **not** put `DATA_GOV_SG_API_KEY` in the inference image

---

## 2) Package model artifacts for SageMaker

SageMaker mounts the model tarball at `/opt/ml/model`.

```bash
mkdir -p /tmp/urti-model
cp models/gbm_pct_target.pkl models/model_registry.json /tmp/urti-model/
tar -czf /tmp/model.tar.gz -C /tmp/urti-model .
aws s3 cp /tmp/model.tar.gz s3://YOUR_BUCKET/models/gbm/model.tar.gz
```

---

## 3) Build & push the inference image

From the **repo root**:

```bash
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
REGION=ap-southeast-1
REPO=urti-gbm-inference
URI="$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com/$REPO"

aws ecr create-repository --repository-name "$REPO" --region "$REGION" || true
aws ecr get-login-password --region "$REGION" \
  | docker login --username AWS --password-stdin "$ACCOUNT_ID.dkr.ecr.$REGION.amazonaws.com"

docker build -f serving/sagemaker/Dockerfile -t "$REPO:latest" .
docker tag "$REPO:latest" "$URI:latest"
docker push "$URI:latest"
```

### Local smoke test (before push)

```bash
mkdir -p /tmp/opt/ml/model
cp models/gbm_pct_target.pkl models/model_registry.json /tmp/opt/ml/model/

docker build -f serving/sagemaker/Dockerfile -t urti-gbm-inference:local .
docker run --rm -p 8080:8080 \
  -v /tmp/opt/ml/model:/opt/ml/model:ro \
  urti-gbm-inference:local
```

In another terminal:

```bash
curl -s http://localhost:8080/ping

curl -s -X POST http://localhost:8080/invocations \
  -H 'Content-Type: application/json' \
  -d '{
    "instances": [{
      "urti_lag_1w_avg": 2663,
      "urti_prev_4w_mean": 2482.75,
      "target_week_public_holiday_count": 0,
      "target_week_has_long_weekend": 0,
      "pm25_sg_mean_ug_m3_days_1_to_3": 9.253,
      "psi_sg_mean_days_1_to_3": 39.0363,
      "air_temperature_mean_c_days_1_to_3": 27.3477,
      "rainfall_mean_station_total_mm_days_1_to_3": 11.653,
      "relative_humidity_mean_percent_days_1_to_3": 82.956,
      "wind_speed_mean_knots_days_1_to_3": 3.6967,
      "wind_direction_sin_mean_days_1_to_3": 0.5,
      "wind_direction_cos_mean_days_1_to_3": 0.8
    }]
  }'
```

---

## 4) Create SageMaker model + endpoint

Replace placeholders (`ROLE_ARN`, `URI`, bucket).

```bash
ROLE_ARN="arn:aws:iam::ACCOUNT_ID:role/service-role/AmazonSageMaker-ExecutionRole-XXXX"
IMAGE_URI="$URI:latest"
MODEL_DATA="s3://YOUR_BUCKET/models/gbm/model.tar.gz"

aws sagemaker create-model \
  --model-name urti-gbm-prod \
  --primary-container Image="$IMAGE_URI",ModelDataUrl="$MODEL_DATA",Mode=SingleModel \
  --execution-role-arn "$ROLE_ARN"

aws sagemaker create-endpoint-config \
  --endpoint-config-name urti-gbm-prod-config \
  --production-variants VariantName=AllTraffic,ModelName=urti-gbm-prod,InitialInstanceCount=1,InstanceType=ml.t3.medium,InitialVariantWeight=1

aws sagemaker create-endpoint \
  --endpoint-name urti-gbm-prod \
  --endpoint-config-name urti-gbm-prod-config
```

Wait until status is `InService`, then invoke:

```bash
aws sagemaker-runtime invoke-endpoint \
  --endpoint-name urti-gbm-prod \
  --content-type application/json \
  --body '{"instances":[{"urti_lag_1w_avg":2663,"urti_prev_4w_mean":2482.75,"target_week_public_holiday_count":0,"target_week_has_long_weekend":0,"pm25_sg_mean_ug_m3_days_1_to_3":9.253,"psi_sg_mean_days_1_to_3":39.0363,"air_temperature_mean_c_days_1_to_3":27.3477,"rainfall_mean_station_total_mm_days_1_to_3":11.653,"relative_humidity_mean_percent_days_1_to_3":82.956,"wind_speed_mean_knots_days_1_to_3":3.6967,"wind_direction_sin_mean_days_1_to_3":0.5,"wind_direction_cos_mean_days_1_to_3":0.8}]}' \
  /tmp/out.json && cat /tmp/out.json
```

---

## 5) Optional: SageMaker Training job (retrain GBM)

1. Build a training image whose `CMD` runs:

   ```bash
   python -m src.components.train_production_gbm
   ```

   (Copy `src/`, split CSVs from `/opt/ml/input/data/training`, write pickle to `/opt/ml/model`.)

2. Upload training channel to S3 (your `data/split-data` files).
3. `create-training-job` → output `model.tar.gz` to S3 → create a new model/endpoint version.

Prefer **manual / scheduled retrain** (same policy as local `--stage retrain`), not on every data Update.

---

## 6) Wire Streamlit later (optional)

Point predictions at the endpoint with `boto3` `sagemaker-runtime.invoke_endpoint` instead of loading the local pickle. Keep local pickle mode as fallback for demos without AWS.

---

## Files in this repo

| Path | Role |
|------|------|
| `serving/sagemaker/Dockerfile` | Inference image |
| `serving/sagemaker/inference_app.py` | `/ping` + `/invocations` |
| `serving/sagemaker/requirements.txt` | Slim runtime deps |
| `src/components/train_production_gbm.py` | Local/CI GBM train (reuse for training job) |

---

## Cost tip

Delete the endpoint when not demoing:

```bash
aws sagemaker delete-endpoint --endpoint-name urti-gbm-prod
```
