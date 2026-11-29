# SCSE3040-G063-MP027

**Group:** G063  
**Problem:** MP027 – Bakery Bread Sales (Lucknow)  
**Faculty:** Dr. Avantika Saklani  
**Batch:** 90

## Group members

| Enrollment number | Member |
|---|---|
| S24CSEU1287 | Anushka |
| S24CSEU0433 | SUVIDHIJAIN |
| S24CSEU0852 | DODDAYOGESWARI |
| S24CSEU1994 | ChitranshuPandey |

## Project overview

This repository implements a regression MLOps pipeline to predict daily bread sales (`loaves_sold`) for three bakery outlets in Lucknow. The pipeline includes data-quality checks, cleaning, MLflow experiment tracking and model registration, a FastAPI prediction service, Docker, GitHub Actions, Kubernetes manifests, drift monitoring, retraining and holdout inference.

## Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

## Data

The original `train.csv` and `later.csv` files are tracked by the supplied DVC pointer files and are included in the working ZIP for local execution. They are ignored by Git as raw data. Install DVC and refresh the local cache/pointers with `dvc add data/raw/train.csv data/raw/later.csv`. A shared remote can be configured by the group if one is available. `data/raw/holdout_features.csv` is supplied directly in the repository. Do not open and resave source CSVs in spreadsheet software.

## Run the pipeline

```bash
python -m src.bakery_mlops.modeling
```

On Windows PowerShell, the helper `./RUN_STAGE4.ps1` creates the virtual environment, installs dependencies, refreshes DVC tracking, runs the complete MLflow workflow, and executes tests.

This reads `params.yaml`, cleans the original training data, runs three model configurations, logs experiments to `sqlite:///mlflow.db`, registers v1 and v2, compares v1/v2 on the chronological final 30% of `later.csv`, applies the 15% promotion rule, writes `models/model.joblib`, creates `predictions/holdout_predictions.csv`, and updates `reports/findings.yaml`.

## Run tests and API

```bash
pytest -v
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

- `GET /health`
- `POST /predict`

## Docker and Kubernetes

```bash
docker build -t mp027-api:1.0 .
docker run -p 8000:8000 mp027-api:1.0
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

The prediction request uses only features available at inference time. `loaves_in_closing_register` is excluded because it is a post-event leakage column.
