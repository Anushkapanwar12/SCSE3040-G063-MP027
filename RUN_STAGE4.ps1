$ErrorActionPreference = "Stop"

Write-Host "[1/6] Creating Python 3.12 environment..."
if (-not (Test-Path ".venv")) {
    py -3.12 -m venv .venv
}
.\.venv\Scripts\Activate.ps1

Write-Host "[2/6] Installing pinned project dependencies..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

Write-Host "[3/6] Ensuring DVC tracks the supplied original datasets..."
python -m pip install dvc
 dvc add data/raw/train.csv data/raw/later.csv

Write-Host "[4/6] Running training, MLflow registry, monitoring, retraining and holdout inference..."
python -m src.bakery_mlops.modeling

Write-Host "[5/6] Running tests..."
pytest -v

Write-Host "[6/6] Checking required outputs..."
if (-not (Test-Path "mlflow.db")) { throw "mlflow.db was not created" }
if (-not (Test-Path "models/model.joblib")) { throw "Champion model missing" }
if (-not (Test-Path "predictions/holdout_predictions.csv")) { throw "Holdout predictions missing" }
Write-Host "Stage 4 local run completed. Review reports/findings.yaml before committing."
