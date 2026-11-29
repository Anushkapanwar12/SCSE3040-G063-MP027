"""Model training, MLflow tracking, retraining and holdout inference."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import joblib
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, GradientBoostingRegressor
from .cleaning import FEATURES, NUMERIC_FEATURES, TARGET, clean_training_data, clean_inference_data, inspect_data_issues
from .monitoring import calculate_psi, evaluate_by_group


def load_config(path="params.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_pipeline(model):
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    pre = ColumnTransformer([("num", numeric, NUMERIC_FEATURES),
                             ("cat", categorical, ["day_type", "outlet"])])
    return Pipeline([("preprocess", pre), ("regressor", model)])


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _model_candidates(seed):
    return [
        ("random_forest_300", RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.9, random_state=seed, n_jobs=-1)),
        ("extra_trees_400", ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.9, random_state=seed, n_jobs=-1)),
        ("gradient_boosting", GradientBoostingRegressor(n_estimators=250, learning_rate=0.035, max_depth=2, loss="huber", random_state=seed)),
    ]


def run_pipeline(config_path="params.yaml"):
    cfg = load_config(config_path)
    paths, mc, settings = cfg["paths"], cfg["mlflow"], cfg["model"]
    train_path, later_path, holdout_path = paths["train"], paths["later"], paths["holdout"]
    raw_train = pd.read_csv(train_path)
    later = pd.read_csv(later_path)
    holdout = pd.read_csv(holdout_path)
    data_hash = sha256_file(train_path)
    cleaned = clean_training_data(raw_train)
    X, y = cleaned[FEATURES], cleaned[TARGET]
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=settings["validation_size"], random_state=settings["random_state"])

    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient
    mlflow.set_tracking_uri(mc["tracking_uri"])
    mlflow.set_experiment(mc["experiment_name"])
    registered_name = mc["registered_model_name"]
    best = None
    best_mae = float("inf")
    for name, estimator in _model_candidates(settings["random_state"]):
        pipeline = make_pipeline(estimator)
        with mlflow.start_run(run_name=f"v1_{name}") as run:
            pipeline.fit(X_train, y_train)
            val_mae = float(mean_absolute_error(y_val, pipeline.predict(X_val)))
            mlflow.log_params({"model": name, "data_sha256": data_hash,
                               "random_state": settings["random_state"],
                               "validation_size": settings["validation_size"]})
            mlflow.log_metric("mae_validation", val_mae)
            mlflow.sklearn.log_model(pipeline, artifact_path="model",
                                     serialization_format="cloudpickle")
            if val_mae < best_mae:
                best_mae, best = val_mae, (pipeline, run.info.run_id)

    # Use all cleaned Jan-Jun rows to create final v1 model after selection.
    best_name = best[0].named_steps["regressor"].__class__.__name__
    best_estimator = next(est for name, est in _model_candidates(settings["random_state"]) if est.__class__.__name__ == best_name)
    v1 = make_pipeline(best_estimator)
    v1.fit(X, y)
    # Log/register the selected final v1 explicitly as version 1 if model was created by first candidate runs.
    with mlflow.start_run(run_name="v1_final_fit") as run:
        mlflow.log_params({"model": best_name, "data_sha256": data_hash, "training_rows": len(cleaned)})
        mlflow.log_metric("mae_validation_selected", best_mae)
        mlflow.sklearn.log_model(v1, artifact_path="model", registered_model_name=registered_name,
                                 serialization_format="cloudpickle")
        v1_run_id = run.info.run_id

    client = MlflowClient()
    # Ensure v1 alias points to the latest version produced by the v1 final run.
    versions = client.search_model_versions(f"name='{registered_name}'")
    v1_version = max(int(v.version) for v in versions)
    client.set_registered_model_alias(registered_name, "champion", str(v1_version))

    # PSI between cleaned train and later. The original clean training transform is used.
    clean_later = clean_inference_data(later)
    psi = {col: calculate_psi(cleaned[col], clean_later[col], bins=settings["psi_bins"]) for col in NUMERIC_FEATURES}
    mae_by_group = evaluate_by_group(v1, later)

    # Time-ordered holdback: first 70% of later for retraining, last 30% check.
    later_sorted = clean_later.sort_values("date", kind="stable").reset_index(drop=True)
    split = int(len(later_sorted) * 0.70)
    later_fit, check = later_sorted.iloc[:split].copy(), later_sorted.iloc[split:].copy()
    v1_check = float(mean_absolute_error(check[TARGET], v1.predict(check[FEATURES])))
    combined = pd.concat([cleaned, later_fit], ignore_index=True)
    v2 = make_pipeline(best_estimator.__class__(**best_estimator.get_params()))
    v2.fit(combined[FEATURES], combined[TARGET])
    v2_check = float(mean_absolute_error(check[TARGET], v2.predict(check[FEATURES])))
    improvement = (v1_check - v2_check) / v1_check if v1_check else 0.0
    promote = improvement >= settings["promotion_threshold"]

    with mlflow.start_run(run_name="v2_retraining") as run:
        mlflow.log_params({"model": best_name, "data_sha256": data_hash,
                           "original_training_rows": len(cleaned), "later_training_rows": len(later_fit),
                           "check_rows": len(check)})
        mlflow.log_metrics({"mae_v1_on_check": v1_check, "mae_v2_on_check": v2_check,
                            "relative_improvement": improvement})
        mlflow.sklearn.log_model(v2, artifact_path="model", registered_model_name=registered_name,
                                 serialization_format="cloudpickle")
        v2_run_id = run.info.run_id
    versions = client.search_model_versions(f"name='{registered_name}'")
    v2_version = max(int(v.version) for v in versions)
    if promote:
        champion, champion_version = v2, v2_version
        client.set_registered_model_alias(registered_name, "champion", str(v2_version))
    else:
        champion, champion_version = v1, v1_version
        client.set_registered_model_alias(registered_name, "champion", str(v1_version))

    os.makedirs(Path(paths["model"]).parent, exist_ok=True)
    joblib.dump(champion, paths["model"])
    clean_holdout = clean_inference_data(holdout)
    preds = champion.predict(clean_holdout[FEATURES])
    os.makedirs(Path(paths["predictions"]).parent, exist_ok=True)
    pd.DataFrame({"record_id": holdout["record_id"], "prediction": preds}).to_csv(paths["predictions"], index=False)

    issues = inspect_data_issues(raw_train, holdout)
    findings = {
        "group_id": "G063", "problem_id": "MP027", "data_issues": issues,
        "tracking": {"experiment_name": mc["experiment_name"], "best_run_id": v1_run_id,
                     "registered_model_name": registered_name, "champion_version": int(champion_version)},
        "monitoring": {"psi": psi, "most_drifted_feature": max(psi, key=psi.get),
                       "mae_by_group": mae_by_group,
                       "worst_served_group": max(mae_by_group, key=mae_by_group.get),
                       "mae_v1_on_check": v1_check, "mae_v2_on_check": v2_check,
                       "decision": "promote" if promote else "keep"}
    }
    with open(paths["findings"], "w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False, allow_unicode=True)
    return {"data_sha256": data_hash, "v1_validation_mae": best_mae,
            "mae_by_group": mae_by_group, "psi": psi, "mae_v1_on_check": v1_check,
            "mae_v2_on_check": v2_check, "relative_improvement": improvement,
            "decision": "promote" if promote else "keep", "champion_version": int(champion_version),
            "holdout_rows": len(holdout), "v1_run_id": v1_run_id, "v2_run_id": v2_run_id}

if __name__ == "__main__":
    import json
    print(json.dumps(run_pipeline(), indent=2))
