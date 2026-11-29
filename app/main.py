"""MP027 prediction service.

POST /predict  -> predicted loaves_sold for one outlet-day
GET  /health   -> {"status": "ok", ...}

The model file (models/model.joblib, path can be changed with the
MODEL_PATH environment variable) must be a scikit-learn Pipeline that takes
a DataFrame with the 8 request columns below and does its own encoding.
"""
import json
import logging
import os
import sys
import time
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")

FEATURES = ["price_rs", "temp_c", "footfall_index", "competitor_shops",
            "shelf_hours", "orders_previous_day", "day_type", "outlet"]


# ---------------------------------------------------------------- logging --
class JsonFormatter(logging.Formatter):
    """Turn every log record into one JSON line."""

    def format(self, record):
        entry = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # extra={"fields": {...}} adds structured data to the line
        entry.update(getattr(record, "fields", {}))
        return json.dumps(entry)


def get_logger():
    logger = logging.getLogger("mp027")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)   # screen, never a file
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


logger = get_logger()


# ----------------------------------------------------------------- schema --
class PredictRequest(BaseModel):
    # extra="forbid": the body must have exactly these fields
    model_config = ConfigDict(extra="forbid")

    # Client rule 2: price below 10 rupees is always a typing mistake.
    price_rs: float = Field(..., ge=10, description="price of a loaf, rupees")
    temp_c: float = Field(..., description="maximum temperature, deg C")
    footfall_index: float = Field(..., ge=0, description="street footfall index")
    competitor_shops: int = Field(..., ge=0, description="bakeries within 500 m")
    # Client rule 1: more than 25 hours open is impossible.
    shelf_hours: float = Field(..., ge=0, le=25, description="hours open")
    orders_previous_day: int = Field(..., ge=0, description="loaves sold the day before")
    day_type: Literal["weekday", "weekend", "festival"]
    outlet: Literal["Station Road", "Mall Road", "College Gate"]


class PredictResponse(BaseModel):
    loaves_sold: float
    model_path: str


# ------------------------------------------------------------------ model --
_model = None


def load_model(path=MODEL_PATH):
    """Load the model once and keep it in memory. Returns None if missing."""
    global _model
    if _model is None and os.path.exists(path):
        _model = joblib.load(path)
        logger.info("model loaded", extra={"fields": {"model_path": path}})
    return _model


def set_model(model):
    """Used by the tests to plug in a small model."""
    global _model
    _model = model


# -------------------------------------------------------------------- app --
app = FastAPI(title="MP027 Bakery Bread Sales API", version="1.0")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": load_model() is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    model = load_model()
    if model is None:
        raise HTTPException(status_code=503, detail="model not loaded")

    start = time.perf_counter()
    row = pd.DataFrame([req.model_dump()], columns=FEATURES)
    prediction = float(model.predict(row)[0])
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    # One JSON line per prediction. No personal data exists in this request.
    logger.info("prediction", extra={"fields": {
        "event": "prediction",
        "outlet": req.outlet,
        "day_type": req.day_type,
        "prediction": round(prediction, 2),
        "latency_ms": latency_ms,
    }})
    return PredictResponse(loaves_sold=prediction, model_path=MODEL_PATH)
