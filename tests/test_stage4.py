import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from src.bakery_mlops.cleaning import clean_training_data, clean_inference_data, FEATURES
from src.bakery_mlops.monitoring import calculate_psi, evaluate_by_group


def test_cleaning_removes_duplicates_and_normalizes_categories():
    frame = pd.DataFrame({
        "record_id": ["a", "a", "b"], "date": ["2026-01-01"] * 3,
        "day_type": [" weekend", " weekend", "FESTIVAL "],
        "price_rs": [40, 40, 50], "temp_c": [20, 20, 22],
        "footfall_index": [50, 50, 60], "competitor_shops": [2, 2, 3],
        "shelf_hours": [10, 10, 11], "orders_previous_day": [200, 200, 220],
        "outlet": ["Mall Road"] * 3, "loaves_in_closing_register": [200, 200, 210],
        "loaves_sold": [200, 200, 210],
    })
    cleaned = clean_training_data(frame)
    assert len(cleaned) == 2
    assert set(cleaned.day_type) == {"weekend", "festival"}
    assert "loaves_in_closing_register" not in FEATURES


def test_target_extra_zero_is_corrected_but_501_is_not():
    frame = pd.DataFrame({
        "record_id": ["a", "b"], "date": ["2026-01-01", "2026-01-02"],
        "day_type": ["weekday", "weekday"], "price_rs": [40, 40],
        "temp_c": [20, 20], "footfall_index": [50, 50],
        "competitor_shops": [2, 2], "shelf_hours": [10, 10],
        "orders_previous_day": [200, 200], "outlet": ["Mall Road", "Mall Road"],
        "loaves_in_closing_register": [200, 496], "loaves_sold": [200, 501],
    })
    cleaned = clean_training_data(frame)
    assert cleaned.loc[0, "loaves_sold"] == 200
    assert cleaned.loc[1, "loaves_sold"] == 501


def test_psi_is_near_zero_for_same_distribution():
    values = pd.Series(np.arange(100, dtype=float))
    assert calculate_psi(values, values.copy(), bins=10) < 1e-8


def test_evaluate_by_group_returns_each_outlet():
    rows = []
    for outlet in ["Station Road", "Mall Road"]:
        rows.append({"record_id": outlet, "date": "2026-07-01", "price_rs": 40,
                     "temp_c": 25, "footfall_index": 50, "competitor_shops": 2,
                     "shelf_hours": 10, "orders_previous_day": 200,
                     "day_type": "weekday", "outlet": outlet, "loaves_sold": 200})
    frame = pd.DataFrame(rows)
    model = DummyRegressor(strategy="constant", constant=200).fit(np.zeros((2, 1)), [200, 200])
    class ConstantModel:
        def predict(self, X): return np.full(len(X), 200.0)
    scores = evaluate_by_group(ConstantModel(), frame)
    assert set(scores) == {"Station Road", "Mall Road"}
    assert all(value == 0 for value in scores.values())
