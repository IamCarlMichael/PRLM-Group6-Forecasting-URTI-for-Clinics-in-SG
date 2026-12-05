# SageMaker real-time inference image for production GBM.
# Expects model artifacts at /opt/ml/model (gbm_pct_target.pkl + optional model_registry.json).
FROM python:3.9-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY serving/sagemaker/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# From-scratch GBM class must be importable when unpickling.
COPY src/gbm_from_scratch.py /app/src/gbm_from_scratch.py
COPY src/__init__.py /app/src/__init__.py
COPY serving/sagemaker/inference_app.py /app/inference_app.py

ENV PYTHONPATH=/app:/app/src
ENV SAGEMAKER_MODEL_DIR=/opt/ml/model
ENV SAGEMAKER_BIND_TO_PORT=8080

EXPOSE 8080

# SageMaker sends traffic to port 8080.
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "1", "--timeout", "60", "inference_app:app"]
