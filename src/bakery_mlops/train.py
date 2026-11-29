
import os
import yaml
import joblib
import mlflow
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from mlflow.models import infer_signature


# Load configuration
with open("params.yaml", "r") as file:
    params = yaml.safe_load(file)

# Load dataset
df = pd.read_csv(params["data"]["path"])

# Remove duplicate records
df = df.drop_duplicates()

# Remove rows with missing target values
df = df.dropna(subset=[params["data"]["target"]])
# Correct factor-of-10 target errors

# Identify and correct factor-of-10 target errors
target = params["data"]["target"]

typo_mask = (
    (df[target] > 500) &
    (df[target] % 10 == 0) &
    ((df[target] / 10).between(25, 500))
)

df.loc[typo_mask, target] = df.loc[typo_mask, target] / 10

print("Target typos corrected:", typo_mask.sum())

# Remove target values that cannot be valid sales counts
df = df[df[params["data"]["target"]] >= 0]

# Remove data leakage column if present
if "loaves_in_closing_register" in df.columns:
    df = df.drop(columns=["loaves_in_closing_register"])

# Standardise spelling variants in day_type
df["day_type"] = df["day_type"].replace({
    "week day": "weekday",
    "weekend ": "weekend",
    "Weekday": "weekday"
})