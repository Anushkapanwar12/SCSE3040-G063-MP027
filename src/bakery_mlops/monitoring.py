"""Data drift and model performance monitoring."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from .cleaning import NUMERIC_FEATURES, FEATURES, TARGET, clean_inference_data


def calculate_psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index using reference quantile bins."""
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("PSI requires non-empty reference and current samples")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        edges = np.array([-np.inf, np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf
    ref_counts = np.histogram(ref, bins=edges)[0].astype(float)
    cur_counts = np.histogram(cur, bins=edges)[0].astype(float)
    ref_pct = np.clip(ref_counts / ref_counts.sum(), 1e-6, None)
    cur_pct = np.clip(cur_counts / cur_counts.sum(), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def evaluate_by_group(model, data: pd.DataFrame) -> dict:
    frame = clean_inference_data(data)
    preds = model.predict(frame[FEATURES])
    frame = frame.copy()
    frame["_prediction"] = preds
    return {str(group): float(mean_absolute_error(g[TARGET], g["_prediction"]))
            for group, g in frame.groupby("outlet")}
