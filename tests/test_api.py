"""Tests for the prediction service.

They do not need the CSVs or the real model (neither is in git): a tiny
pipeline is trained on a few made-up rows inside the test.
"""
import json
import logging

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app import main
from app.main import FEATURES, JsonFormatter, app

NUMERIC = FEATURES[:6]
CATEGORICAL = ["day_type", "outlet"]

GOOD = {
    "price_rs": 45, "temp_c": 25.0, "footfall_index": 60,
    "competitor_shops": 3, "shelf_hours": 12.0, "orders_previous_day": 250,
    "day_type": "weekend", "outlet": "Mall Road",
}


def tiny_model():
    rows = []
    for i, (day, outlet) in enumerate([
        ("weekday", "Station Road"), ("weekend", "Mall Road"),
        ("festival", "College Gate"), ("weekend", "Station Road"),
        ("weekday", "Mall Road"), ("festival", "Station Road"),
    ]):
        rows.append({**GOOD, "price_rs": 30 + 5 * i, "shelf_hours": 6 + i,
                     "day_type": day, "outlet": outlet,
                     "loaves_sold": 200 + 20 * i})
    df = pd.DataFrame(rows)
    pre = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = Pipeline([("pre", pre), ("reg", LinearRegression())])
    return model.fit(df[FEATURES], df["loaves_sold"])


@pytest.fixture
def client():
    main.set_model(tiny_model())
    yield TestClient(app)
    main.set_model(None)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_ok(client):
    r = client.post("/predict", json=GOOD)
    assert r.status_code == 200
    assert isinstance(r.json()["loaves_sold"], float)


def test_shelf_hours_above_25_rejected(client):
    r = client.post("/predict", json={**GOOD, "shelf_hours": 25.5})
    assert r.status_code == 422


def test_shelf_hours_exactly_25_allowed(client):
    r = client.post("/predict", json={**GOOD, "shelf_hours": 25})
    assert r.status_code == 200


def test_price_below_10_rejected(client):
    r = client.post("/predict", json={**GOOD, "price_rs": 9.99})
    assert r.status_code == 422


def test_missing_field_rejected(client):
    body = dict(GOOD)
    del body["outlet"]
    assert client.post("/predict", json=body).status_code == 422


def test_extra_field_rejected(client):
    body = {**GOOD, "loaves_in_closing_register": 300}
    assert client.post("/predict", json=body).status_code == 422


def test_unknown_outlet_rejected(client):
    body = {**GOOD, "outlet": "Hazratganj"}
    assert client.post("/predict", json=body).status_code == 422


def test_no_model_gives_503(monkeypatch):
    monkeypatch.setattr(main, "load_model", lambda: None)
    r = TestClient(app).post("/predict", json=GOOD)
    assert r.status_code == 503


def test_log_line_is_json():
    record = logging.LogRecord("mp027", logging.INFO, __file__, 1,
                               "prediction", None, None)
    record.fields = {"prediction": 123.4}
    line = json.loads(JsonFormatter().format(record))
    assert line["message"] == "prediction"
    assert line["prediction"] == 123.4
