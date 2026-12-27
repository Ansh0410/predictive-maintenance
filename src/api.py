"""Local inference only. From the project root run:
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
Use only a trusted local registry and model artifacts.
"""
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
import math
from pathlib import Path
from threading import Lock
from typing import Any, Literal

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.artifacts import load_dict
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
NAME = "EngineConditionClassifier"
ALIAS = "champion"
LOG = logging.getLogger("uvicorn.error")

# External JSON names map to the exact column names used by the fitted pipeline.
COLUMNS = {
    "engine_rpm": "Engine rpm",
    "lub_oil_pressure": "Lub oil pressure",
    "fuel_pressure": "Fuel pressure",
    "coolant_pressure": "Coolant pressure",
    "lub_oil_temp": "lub oil temp",
    "coolant_temp": "Coolant temp",
}


class Reading(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False,
                              json_schema_extra={"example": {
                                  "engine_rpm": 1200, "lub_oil_pressure": 3.2,
                                  "fuel_pressure": 6.5, "coolant_pressure": 2.1,
                                  "lub_oil_temp": 85, "coolant_temp": 92}})
    engine_rpm: float = Field(ge=0)
    lub_oil_pressure: float
    fuel_pressure: float
    coolant_pressure: float
    lub_oil_temp: float
    coolant_temp: float


class Prediction(BaseModel):
    model_version: str
    promotion_run_id: str
    probability_class_1: float
    threshold: float
    predicted_class: Literal[0, 1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class Bundle:
    key: tuple
    model: Any
    features: tuple
    threshold: float
    positive_index: int

    def info(self):
        version, source_run, _, promotion, evaluation = self.key
        return dict(model_name=NAME, alias=ALIAS, model_version=version,
                    training_run_id=source_run, promotion_run_id=promotion,
                    evaluation_run_id=evaluation, features=list(self.features),
                    threshold=self.threshold, positive_class=1, comparison_operator=">=")


class ChampionStore:
    """Check the alias each request. Cache a model and its matching rule together."""
    def __init__(self, client):
        self.client = client
        self.cached = None
        self.lock = Lock()

    def identity(self):
        mv = self.client.get_model_version_by_alias(NAME, ALIAS)
        tags = mv.tags
        require(mv.status == "READY" and tags.get("approval_status") == "approved",
                "Champion is not approved and ready")
        audit = tags.get("promotion_run_id")
        evaluation = tags.get("approved_evaluation_run_id")
        require(audit and evaluation and mv.run_id, "Missing approval evidence")
        require(tags.get("evaluation_run_id") == evaluation and
                tags.get("evaluation_status") == "completed" and tags.get("recommendation") == "GO",
                "Evaluation changed or GO is missing. Review approval.")
        return str(mv.version), mv.run_id, mv.source, audit, evaluation

    def load(self, key):
        version, source_run, source, audit_id, eval_id = key
        audit = self.client.get_run(audit_id)
        evaluation = self.client.get_run(eval_id)
        training = self.client.get_run(source_run)
        for run in (training, evaluation, audit):
            require(run.info.status == "FINISHED" and run.info.lifecycle_stage == "active",
                    "Referenced run is incomplete or deleted")
        a = audit.data.tags
        require(a.get("promotion_status") == "verified" and a.get("model_name") == NAME
                and a.get("model_version") == version and a.get("evaluation_run_id") == eval_id,
                "Promotion evidence does not match champion")
        params = evaluation.data.params
        require(params.get("source_run_id") == source_run and params.get("source_model") == source
                and params.get("model_name") == NAME and params.get("model_version") == version
                and evaluation.data.tags.get("recommendation") == "GO", "Evaluation mismatch")

        rule = load_dict(f"runs:/{source_run}/decision_config.json")
        features = tuple(rule["features"])
        require(len(features) == len(COLUMNS) and set(features) == set(COLUMNS.values()),
                "Unexpected sensor schema")
        threshold = float(rule["threshold"])
        require(rule["model_uri"] == source and rule["positive_class"] == 1 and
                rule["comparison_operator"] == ">=" and 0 <= threshold <= 1 and
                threshold == float(params["threshold"]) and
                math.isclose(threshold, training.data.metrics["matched_threshold"], abs_tol=1e-8),
                "Threshold or decision rule mismatch")
        # Pin a numeric version. The alias could change during loading.
        model = mlflow.sklearn.load_model(f"models:/{NAME}/{version}")
        require(set(model.classes_) == {0, 1}, "Unexpected model classes")
        if hasattr(model, "feature_names_in_"):
            require(tuple(model.feature_names_in_) == features, "Feature order mismatch")
        return Bundle(key, model, features, threshold, list(model.classes_).index(1))

    def get(self):
        with self.lock:
            key = self.identity()
            if self.cached is None or self.cached.key != key:
                bundle = self.load(key)
                require(self.identity() == key, "Champion changed while loading. Retry.")
                self.cached = bundle
            return self.cached


@asynccontextmanager
async def lifespan(app):
    db = ROOT / "mlflow.db"
    if not db.is_file():
        raise RuntimeError(f"Missing {db}. Save api.py under the project's src folder.")
    uri = f"sqlite:///{db.as_posix()}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    app.state.store = ChampionStore(MlflowClient())
    yield


app = FastAPI(title="Engine Condition API", version="1.0", lifespan=lifespan,
              description="Local demonstration. Returns the model class and score for one sensor reading.")


def current():
    try:
        return app.state.store.get()
    except Exception:
        LOG.exception("Unable to resolve an approved champion")
        raise HTTPException(503, "Champion unavailable. Check the API terminal and promotion status.") from None


@app.get("/health")
def health():
    """Readiness check. Returns 503 if a verified champion cannot be loaded."""
    return {"status": "ready", "model_version": current().key[0]}


@app.get("/model-info")
def model_info():
    return current().info()


@app.post("/predict", response_model=Prediction)
def predict(reading: Reading):
    bundle = current()
    row = {COLUMNS[k]: v for k, v in reading.model_dump().items()}
    x = pd.DataFrame([row], columns=list(bundle.features), dtype=float)
    try:
        prob = float(bundle.model.predict_proba(x)[0, bundle.positive_index])
        require(0 <= prob <= 1, "Invalid probability")
    except Exception:
        LOG.exception("Prediction failed")
        raise HTTPException(500, "Prediction failed. Check the API terminal.") from None
    return Prediction(model_version=bundle.key[0], promotion_run_id=bundle.key[3],
                      probability_class_1=prob, threshold=bundle.threshold,
                      predicted_class=int(prob >= bundle.threshold))
