import pytest
from fastapi.testclient import TestClient

import src.api.main as api
from src.models.common import FEATURES, LOOKBACK

client = TestClient(api.app)


def _rows(value=1.0):
    return [[value] * len(FEATURES) for _ in range(LOOKBACK)]


def test_read_root():
    response = client.get("/")
    assert response.status_code == 200 and "Next Hour Prediction" in response.text


def test_get_latest_no_data(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    response = client.get("/latest")
    assert response.status_code == 200 and "error" in response.json()


def test_metrics_without_a_trained_model(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert client.get("/metrics").json() == {"f1_score": "N/A", "rmse": "N/A"}


def test_predict_returns_a_consistent_direction_and_confidence():
    body = client.post("/predict", json={"features": _rows()}).json()
    assert body["direction"] in ("up", "down")
    assert body["confidence"] >= 0.5                           # confidence in the named direction
    expected = body["probability_up"] if body["direction"] == "up" else 1 - body["probability_up"]
    assert body["confidence"] == pytest.approx(expected, abs=1e-3)


def test_predict_applies_the_scaler_the_model_was_trained_with(monkeypatch):
    raw = _rows(5000.0)
    monkeypatch.setattr(api, "scaler", None)
    unscaled = client.post("/predict", json={"features": raw}).json()["probability_up"]
    monkeypatch.setattr(api, "scaler", {"mean": [5000.0] * len(FEATURES), "std": [10.0] * len(FEATURES)})
    scaled = client.post("/predict", json={"features": raw}).json()["probability_up"]
    assert unscaled != scaled


@pytest.mark.parametrize("payload", [
    {}, {"features": "x"}, {"features": _rows()[:5]},
    {"features": [row[:4] for row in _rows()]},
    {"features": [["a"] * len(FEATURES)] * LOOKBACK},
    {"features": [[None] * len(FEATURES)] * LOOKBACK},
    {"features": [[float("nan")] * len(FEATURES)] * LOOKBACK},
])
def test_predict_rejects_malformed_input_with_422_not_500(payload):
    response = client.post("/predict", json=payload) if "nan" not in str(payload) else \
        client.post("/predict", content=str(payload).replace("'", '"').replace("nan", "NaN"),
                    headers={"Content-Type": "application/json"})
    assert response.status_code == 422
