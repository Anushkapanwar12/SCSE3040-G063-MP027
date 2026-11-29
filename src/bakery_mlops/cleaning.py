"""Data validation and cleaning for MP027 Bakery Bread Sales."""
from __future__ import annotations
import pandas as pd

FEATURES = [
    "price_rs", "temp_c", "footfall_index", "competitor_shops",
    "shelf_hours", "orders_previous_day", "day_type", "outlet",
]
NUMERIC_FEATURES = FEATURES[:6]
TARGET = "loaves_sold"
LEAKAGE_COLUMN = "loaves_in_closing_register"


def normalize_day_type(values: pd.Series) -> pd.Series:
    """Normalize capitalization, whitespace and known abbreviated spellings."""
    s = values.astype(str).str.strip().str.lower()
    return s.replace({"wee.": "weekend", "fes.": "festival"})


def clean_training_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean training rows without mutating the source dataframe.

    Removes exact duplicate rows, corrects the known 10x target-entry errors,
    and normalizes day_type. Post-event closing-register data is never used as
    a model feature.
    """
    out = df.copy()
    out = out.drop_duplicates().copy()
    out["date"] = pd.to_datetime(out["date"], errors="raise")
    out["day_type"] = normalize_day_type(out["day_type"])
    # The injected target typos are values above the ordinary target range,
    # recorded as an extra zero. Do not alter the legitimate 501 observation.
    typo_mask = (out[TARGET] > 500) & (out[TARGET] % 10 == 0)
    out.loc[typo_mask, TARGET] = out.loc[typo_mask, TARGET] / 10.0
    out[TARGET] = out[TARGET].astype(float)
    return out


def clean_inference_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply feature-only transformations to later/holdout input data."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="raise")
    out["day_type"] = normalize_day_type(out["day_type"])
    return out


def inspect_data_issues(train: pd.DataFrame, holdout: pd.DataFrame) -> dict:
    """Compute the seven required data-quality findings from original rows."""
    df = train.copy()
    df["date"] = pd.to_datetime(df["date"])
    text_cols = df.select_dtypes(include="object").columns.tolist()
    spelling_col = None
    true_levels = None
    for col in text_cols:
        if col in {"record_id", "date", "outlet"}:
            continue
        normalized = normalize_day_type(df[col]) if col == "day_type" else df[col].astype(str).str.strip().str.lower()
        if normalized.nunique() < df[col].nunique():
            spelling_col, true_levels = col, int(normalized.nunique())
            break

    # Unit mix-up: compare group medians to global median; an injected unit
    # conversion would create a clear order-of-magnitude ratio.
    unit_mixup = {"present": False, "column": None, "group_value": None, "factor": None}
    for col in NUMERIC_FEATURES:
        medians = df.groupby("outlet")[col].median()
        overall = float(df[col].median())
        for group, value in medians.items():
            ratio = float(value / overall) if overall else 1.0
            for factor in (10, 12, 60, 100, 1000):
                if abs(ratio / factor - 1) < 0.15 or abs(ratio * factor - 1) < 0.15:
                    unit_mixup = {"present": True, "column": col, "group_value": group,
                                  "factor": factor if ratio > 1 else 1 / factor}
                    break
            if unit_mixup["present"]:
                break
        if unit_mixup["present"]:
            break

    sentinel = {"present": False, "column": None, "value": None, "count": None}
    sentinel_values = {-1, -9, -99, -999, 999, 9999}
    for col in df.select_dtypes(include="number").columns:
        counts = df[col].value_counts()
        found = counts[counts.index.isin(sentinel_values)]
        if not found.empty:
            value = found.idxmax()
            sentinel = {"present": True, "column": col, "value": int(value), "count": int(found.loc[value])}
            break

    stuck = {"present": False, "column": None, "start_date": None, "end_date": None}
    sensor_cols = NUMERIC_FEATURES
    dedup = df.drop_duplicates().copy()
    for col in sensor_cols:
        for _, group in dedup.groupby("outlet"):
            group = group.sort_values("date").drop_duplicates("date")
            # A run is a sequence of identical readings, not a sequence of
            # True/False equality flags. Require at least seven consecutive
            # calendar-day observations before calling it a stuck sensor.
            run_ids = group[col].ne(group[col].shift()).cumsum()
            for _, run in group.groupby(run_ids):
                consecutive = run["date"].diff().dt.days.dropna().eq(1).all()
                if len(run) >= 7 and consecutive:
                    stuck = {"present": True, "column": col,
                             "start_date": run["date"].min().strftime("%Y-%m-%d"),
                             "end_date": run["date"].max().strftime("%Y-%m-%d")}
                    break
            if stuck["present"]:
                break
        if stuck["present"]:
            break

    typo_count = int(((df[TARGET] > 500) & (df[TARGET] % 10 == 0)).sum())
    normalized_levels = int(normalize_day_type(df["day_type"]).nunique())
    return {
        "leaking_column": {"present": LEAKAGE_COLUMN in df.columns and LEAKAGE_COLUMN not in holdout.columns,
                           "column": LEAKAGE_COLUMN if LEAKAGE_COLUMN in df.columns and LEAKAGE_COLUMN not in holdout.columns else None},
        "unit_mixup": unit_mixup,
        "sentinel_value": sentinel,
        "duplicate_rows": {"present": bool(df.duplicated().sum()), "count": int(df.duplicated().sum())},
        "stuck_sensor": stuck,
        "target_typos": {"present": typo_count > 0, "count": typo_count},
        "spelling_variants": {"present": spelling_col is not None,
                              "column": spelling_col, "true_levels": true_levels},
    }
