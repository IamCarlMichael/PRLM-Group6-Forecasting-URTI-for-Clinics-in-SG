## Forecasting URTI for Clinics in Singapore

End-to-end ML project (Group 6) for forecasting Upper Respiratory Tract Infection (URTI) case demand across clinics in Singapore.

1. Docker Build checked
2. Github Workflow
3. Iam User In AWS

## Project Structure

```text
.
├── .github/workflows/main.yaml
├── artifacts/
├── logs/
├── notebook/
│   └── data/urti.csv
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   ├── pipeline/
│   │   └── predict_pipeline.py
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
├── templates/
├── app.py
├── Dockerfile
├── requirements.txt
└── setup.py
```

## Local Setup

```bash
python3 -m venv myenv
source myenv/bin/activate
pip install -r requirements.txt
python src/components/data_ingestion.py
python app.py
```

## Docker Setup In EC2 commands to be Executed

#optional

sudo apt-get update -y

sudo apt-get upgrade

#required

curl -fsSL https://get.docker.com -o get-docker.sh

sudo sh get-docker.sh

sudo usermod -aG docker ubuntu

newgrp docker

## Configure EC2 as self-hosted runner:

## Setup github secrets:

AWS_ACCESS_KEY_ID=

AWS_SECRET_ACCESS_KEY=

AWS_REGION = ap-southeast-1

AWS_ECR_LOGIN_URI = demo>>  548597179073.dkr.ecr.ap-southeast-1.amazonaws.com

ECR_REPOSITORY_NAME = urti-forecasting
