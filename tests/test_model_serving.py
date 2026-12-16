import pytest
from fastapi.testclient import TestClient

from src.feature_contract import FEATURES
from src.model_serving import ChurnModelService, build_prediction, validate_feature_payload
from src import serving_api


def valid_features():
    return {name: 0.5 for name in FEATURES}


def test_service_refuses_to_start_without_a_complete_model_snapshot(tmp_path):
    service = ChurnModelService(tmp_path)
    with pytest.raises(FileNotFoundError, match="complete successful model snapshot"):
        service.load()


def test_predict_validates_payload_before_loading_model(tmp_path):
    service = ChurnModelService(tmp_path)
    with pytest.raises(ValueError, match="missing"):
        service.predict([{"features": {}}])


def test_feature_contract_accepts_all_features_in_contract_order():
    result = validate_feature_payload(valid_features())
    assert list(result) == FEATURES
    assert all(value == 0.5 for value in result.values())


@pytest.mark.parametrize("mutation, message", [
    (lambda row: row.pop(FEATURES[0]), "missing"),
    (lambda row: row.update({"unknown_feature": 1}), "unexpected"),
    (lambda row: row.update({FEATURES[0]: float("nan")}), "finite"),
    (lambda row: row.update({FEATURES[0]: float("inf")}), "finite"),
    (lambda row: row.update({FEATURES[0]: True}), "boolean"),
    (lambda row: row.update({FEATURES[0]: "not-a-number"}), "numeric"),
])
def test_feature_contract_rejects_invalid_payloads(mutation, message):
    row = valid_features()
    mutation(row)
    with pytest.raises(ValueError, match=message):
        validate_feature_payload(row)


def test_prediction_applies_calibration_before_threshold():
    result = build_prediction(
        0.4, {"method": "platt", "intercept": 1.0, "slope": 1.0}, 0.6
    )
    assert result["raw_churn_probability"] == pytest.approx(0.4)
    assert result["churn_probability"] > 0.6
    assert result["predicted_churn"] == 1
    assert result["decision_threshold"] == 0.6


def test_prediction_supports_isotonic_and_identity_calibration():
    isotonic = build_prediction(
        0.6, {"method": "isotonic", "upper_bounds": [0.3, 0.8], "values": [0.1, 0.9]}, 0.5
    )
    identity = build_prediction(0.2, {"method": "identity"}, 0.5)
    assert isotonic["churn_probability"] == pytest.approx(0.9)
    assert isotonic["churn_risk"] == "High"
    assert identity["churn_probability"] == pytest.approx(0.2)
    assert identity["predicted_churn"] == 0
    assert identity["churn_risk"] == "Low"


def test_prediction_rejects_invalid_probabilities_and_thresholds():
    with pytest.raises(ValueError, match="Raw model probability"):
        build_prediction(1.2, {"method": "identity"}, 0.5)
    with pytest.raises(ValueError, match="Decision threshold"):
        build_prediction(0.2, {"method": "identity"}, -0.1)


class FakePredictor:
    model = None

    def load(self):
        self.model = object()
        return {"model": "GBT"}

    def predict(self, rows):
        self.load()
        return [{"subscriber_id": row.get("subscriber_id"), "predicted_churn": 1} for row in rows]

    def close(self):
        self.model = None


def test_api_health_and_readiness(monkeypatch):
    fake = FakePredictor()
    monkeypatch.setattr(serving_api, "_predictor", fake)
    monkeypatch.setenv("SERVING_API_KEY", "test-secret")
    client = TestClient(serving_api.app)
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/ready", headers={"X-API-Key": "test-secret"}).json() == {"status": "ready", "model": "GBT"}


def test_api_requires_configured_key_and_rejects_bad_key(monkeypatch):
    monkeypatch.setattr(serving_api, "_predictor", FakePredictor())
    monkeypatch.delenv("SERVING_API_KEY", raising=False)
    client = TestClient(serving_api.app)
    assert client.get("/ready").status_code == 503
    assert client.post("/predict", json={"features": valid_features()}).status_code == 503
    monkeypatch.setenv("SERVING_API_KEY", "test-secret")
    assert client.post(
        "/predict", json={"features": valid_features()}, headers={"X-API-Key": "wrong"}
    ).status_code == 401


def test_api_accepts_authenticated_prediction_and_batch(monkeypatch):
    monkeypatch.setattr(serving_api, "_predictor", FakePredictor())
    monkeypatch.setenv("SERVING_API_KEY", "test-secret")
    client = TestClient(serving_api.app)
    headers = {"X-API-Key": "test-secret"}
    single = client.post("/predict", json={"features": valid_features()}, headers=headers)
    batch = client.post(
        "/predict/batch",
        json={"records": [{"features": valid_features()}, {"subscriber_id": "s2", "features": valid_features()}]},
        headers=headers,
    )
    assert single.status_code == 200
    assert single.json()["predicted_churn"] == 1
    assert batch.status_code == 200
    assert len(batch.json()["predictions"]) == 2
