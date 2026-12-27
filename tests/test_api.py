"""API tests with a simulated champion. Run with python -m pytest tests/test_api.py -q."""
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import api

READING = dict(engine_rpm=1200, lub_oil_pressure=3.2, fuel_pressure=6.5,
               coolant_pressure=2.1, lub_oil_temp=85, coolant_temp=92)
FEATURES = ("Engine rpm", "Lub oil pressure", "Fuel pressure", "Coolant pressure",
            "lub oil temp", "Coolant temp")


@pytest.fixture
def service(monkeypatch):
    # Inject the store directly and skip the lifespan that opens local MLflow.
    model = Mock()
    store = Mock()
    store.get.return_value = api.Bundle(
        ("7", "training", "source", "promotion", "evaluation"),
        model, FEATURES, 0.46, 1,
    )
    monkeypatch.setattr(api.app.state, "store", store, raising=False)
    client = TestClient(api.app)
    try:
        yield client, store, model
    finally:
        client.close()


def test_health_and_model_info(service):
    client, _, _ = service
    assert client.get("/health").json() == {"status": "ready", "model_version": "7"}
    info = client.get("/model-info").json()
    assert info["alias"] == "champion"
    assert info["features"] == list(FEATURES)
    assert info["threshold"] == 0.46


@pytest.mark.parametrize("score, expected", [(0.45, 0), (0.46, 1), (0.47, 1)])
def test_saved_threshold(service, score, expected):
    client, _, model = service
    model.predict_proba.return_value = np.array([[1 - score, score]])
    response = client.post("/predict", json=READING)
    assert response.status_code == 200
    assert response.json() == dict(model_version="7", promotion_run_id="promotion",
                                   probability_class_1=score, threshold=0.46,
                                   predicted_class=expected)
    model.predict_proba.assert_called_once()
    frame = model.predict_proba.call_args.args[0]
    assert list(frame.columns) == list(FEATURES)
    assert frame.iloc[0].tolist() == list(READING.values())


@pytest.mark.parametrize("case", ["missing", "negative_rpm", "extra", "text"])
def test_invalid_readings(service, case):
    client, store, _ = service
    data = READING.copy()
    if case == "missing":
        del data["fuel_pressure"]
    elif case == "negative_rpm":
        data["engine_rpm"] = -1
    elif case == "extra":
        data["unexpected"] = 5
    else:
        data["coolant_temp"] = "hot"
    assert client.post("/predict", json=data).status_code == 422
    store.get.assert_not_called()


def test_champion_unavailable(service):
    client, store, model = service
    store.get.side_effect = RuntimeError("Registry offline")
    assert client.post("/predict", json=READING).status_code == 503
    model.predict_proba.assert_not_called()


def test_invalid_model_score(service):
    client, _, model = service
    model.predict_proba.return_value = np.array([[0, np.nan]])
    assert client.post("/predict", json=READING).status_code == 500
