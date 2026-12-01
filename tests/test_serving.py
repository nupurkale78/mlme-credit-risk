"""Contract, failure-path and API/artifact parity tests."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving.app import create_app
from serving.predictor import Predictor
from serving.schemas import PredictRequest
from src.config import CATEGORICAL, FEATURES


class StubPipeline:
    """Deliberately tiny test double; real artifact parity is tested separately."""
    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        return np.tile([0.7, 0.3], (len(frame), 1))


class BrokenPipeline(StubPipeline):
    def predict_proba(self, frame):
        raise RuntimeError("Simulated scoring failure")


class InvalidScorePipeline(StubPipeline):
    def predict_proba(self, frame):
        return np.tile([float("nan"), 0.3], (len(frame), 1))


class CertainRiskPipeline(StubPipeline):
    def predict_proba(self, frame):
        return np.tile([0.0, 1.0], (len(frame), 1))


@pytest.fixture
def payload():
    return {"record_id": "test-001", "features": {
        name: (0 if name in CATEGORICAL else 10000 if name == "LIMIT_BAL" else 100)
        for name in FEATURES}}


@pytest.fixture
def artifact(tmp_path):
    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": StubPipeline(), "feature_names": list(FEATURES), "threshold": 0.25,
                 "model_version": "test-v1", "training_ranges": {"LIMIT_BAL": {"min": 1000, "max": 50000}}}, path)
    return path


def test_valid_response_and_health(artifact, payload):
    with TestClient(create_app(artifact)) as client:
        assert client.get("/health").json() == {"status": "alive"}
        assert client.get("/ready").status_code == 200
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        result = response.json()
        assert result["record_id"] == payload["record_id"]
        assert result["risk_score"] == pytest.approx(0.3)
        assert result["flag_for_review"] is True
        assert result["model_version"] == "test-v1"
        assert response.headers["X-Request-ID"]


@pytest.mark.parametrize("field,value", [
    ("LIMIT_BAL", "10000"), ("LIMIT_BAL", True), ("LIMIT_BAL", 0),
    ("LIMIT_BAL", 100_000_001), ("PAY_AMT1", -1),
    ("PAY_0", 2.0), ("PAY_0", -3), ("PAY_0", 10), ("PAY_0", True),
])
def test_invalid_values_rejected(artifact, payload, field, value):
    payload["features"][field] = value
    with TestClient(create_app(artifact)) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
        assert all("input" not in detail and "ctx" not in detail
                   for detail in response.json()["detail"])
        if isinstance(value, str):
            assert value not in response.text


def test_unknown_and_absent_fields_rejected(artifact, payload):
    with TestClient(create_app(artifact)) as client:
        payload["features"]["AGE"] = 35
        assert client.post("/predict", json=payload).status_code == 422
        del payload["features"]["AGE"]
        del payload["features"]["LIMIT_BAL"]
        assert client.post("/predict", json=payload).status_code == 422


def test_malformed_json_rejected(artifact):
    with TestClient(create_app(artifact)) as client:
        assert client.post("/predict", content="{not-json", headers={"Content-Type": "application/json"}).status_code == 422


@pytest.mark.parametrize("invalid_value", ["sensitive-value", True, [], {}, 0, None])
def test_invalid_unicode_feature_key_returns_safe_validation_error(artifact, payload, invalid_value):
    import json
    # JSON permits this escape at the syntax level. Interpolating the decoded
    # lone surrogate into a custom validation message used to raise inside
    # Pydantic itself, turning invalid input into an unhandled 500.
    payload["features"]["\ud800"] = invalid_value
    with TestClient(create_app(artifact)) as client:
        response = client.post("/predict", content=json.dumps(payload),
                               headers={"Content-Type": "application/json"})
        assert response.status_code == 422
        assert response.headers["X-Request-ID"]
        assert "sensitive-value" not in response.text
        assert "risk_score" not in response.json()
        assert all("input" not in detail and "ctx" not in detail
                   for detail in response.json()["detail"])


def test_nonfinite_rejected_by_contract(payload):
    # JSON disallows NaN and infinity; direct model validation also rejects them.
    for value in [float("nan"), float("inf"), -float("inf")]:
        payload["features"]["BILL_AMT1"] = value
        with pytest.raises(ValueError):
            PredictRequest.model_validate(payload)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonstandard_json_nonfinite_is_safe_422(artifact, payload, value):
    import json
    payload["features"]["BILL_AMT1"] = value
    with TestClient(create_app(artifact)) as client:
        response = client.post("/predict", content=json.dumps(payload), headers={"Content-Type": "application/json"})
        assert response.status_code == 422
        assert "input" not in response.json()["detail"][0]


def test_null_policy(artifact, payload):
    with TestClient(create_app(artifact)) as client:
        for name in FEATURES[:3]:
            payload["features"][name] = None
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert any("imputation" in item for item in response.json()["warnings"])
        payload["features"][FEATURES[3]] = None
        assert client.post("/predict", json=payload).status_code == 422


def test_missing_latest_repayment_warns_without_overriding_threshold(artifact, payload):
    bundle = joblib.load(artifact)
    bundle["threshold"] = 0.5
    joblib.dump(bundle, artifact)
    with TestClient(create_app(artifact)) as client:
        complete = client.post("/predict", json=payload).json()
        assert not any("Latest repayment status" in warning for warning in complete["warnings"])
        payload["features"]["PAY_0"] = None
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        result = response.json()
        assert any("Latest repayment status (PAY_0) is missing" in warning
                   and "manual review" in warning for warning in result["warnings"])
        assert result["flag_for_review"] == (result["risk_score"] >= result["threshold"])
        assert result["flag_for_review"] is False
        assert result["risk_score"] == complete["risk_score"]
        assert result["threshold"] == complete["threshold"]


def test_negative_bill_and_out_of_support_warning(artifact, payload):
    payload["features"]["BILL_AMT1"] = -300
    payload["features"]["LIMIT_BAL"] = 5_000_000
    with TestClient(create_app(artifact)) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert any("Outside observed training range" in item for item in response.json()["warnings"])


def test_unavailable_artifact_abstains(tmp_path, payload):
    with TestClient(create_app(tmp_path / "absent.joblib")) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        response = client.post("/predict", json=payload)
        assert response.status_code == 503
        assert response.json()["detail"]["action"] == "defer_for_manual_review"
        assert "risk_score" not in response.json()


def test_scoring_failure_abstains(artifact, payload):
    with TestClient(create_app(artifact)) as client:
        client.app.state.predictor.pipeline = BrokenPipeline()
        response = client.post("/predict", json=payload)
        assert response.status_code == 500
        assert response.json()["detail"]["code"] == "SCORING_FAILED"
        assert "risk_score" not in response.json()


def test_incompatible_feature_schema_is_not_ready(artifact):
    bundle = joblib.load(artifact)
    bundle["feature_names"] = ["wrong"]
    joblib.dump(bundle, artifact)
    with TestClient(create_app(artifact)) as client:
        assert client.get("/ready").status_code == 503


def test_no_review_threshold_from_training_can_be_served(artifact, payload):
    from src.evaluate import choose_threshold
    # With these validation outcomes, flagging nobody costs less even though
    # every score is exactly one. A cutoff of one would change the decision.
    threshold = choose_threshold([0, 0, 1], [1.0, 1.0, 1.0], fn_cost=1)
    assert threshold == np.nextafter(1.0, np.inf)
    bundle = joblib.load(artifact)
    bundle.update(pipeline=CertainRiskPipeline(), threshold=threshold)
    joblib.dump(bundle, artifact)
    with TestClient(create_app(artifact)) as client:
        assert client.get("/ready").status_code == 200
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        result = response.json()
        assert result["risk_score"] == 1.0
        assert result["threshold"] == threshold
        assert result["flag_for_review"] is False


def test_threshold_above_training_sentinel_is_not_ready(artifact):
    from serving.schemas import PredictResponse
    threshold = np.nextafter(np.nextafter(1.0, np.inf), np.inf)
    bundle = joblib.load(artifact)
    bundle["threshold"] = threshold
    joblib.dump(bundle, artifact)
    with TestClient(create_app(artifact)) as client:
        assert client.get("/ready").status_code == 503
    with pytest.raises(ValueError):
        PredictResponse(record_id="test", risk_score=1.0, threshold=threshold,
                        flag_for_review=False, model_version="test", warnings=[])


@pytest.mark.parametrize("pipeline", [BrokenPipeline(), InvalidScorePipeline()])
def test_startup_canary_rejects_unusable_pipeline(artifact, payload, pipeline):
    bundle = joblib.load(artifact)
    bundle["pipeline"] = pipeline
    joblib.dump(bundle, artifact)
    with TestClient(create_app(artifact)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        response = client.post("/predict", json=payload)
        assert response.status_code == 503
        assert response.json()["detail"]["code"] == "MODEL_UNAVAILABLE"
        assert "risk_score" not in response.json()


def test_real_artifact_api_parity_and_missing_category():
    import json
    root = Path(__file__).resolve().parents[1]
    artifact = root / "artifacts" / "model.joblib"
    example = root / "data" / "example_request.json"
    if not artifact.exists() or not example.exists():
        pytest.skip("Run python -m src.train to generate the real artifact first")
    payload = json.loads(example.read_text())
    direct = Predictor(artifact)
    frame = pd.DataFrame([payload["features"]], columns=FEATURES)
    expected = direct.pipeline.predict_proba(frame)[0, 1]
    with TestClient(create_app(artifact)) as client:
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        assert response.json()["risk_score"] == pytest.approx(expected, abs=1e-12)
        # A valid but potentially unseen category must not crash inference.
        payload["features"][CATEGORICAL[0]] = 9
        assert client.post("/predict", json=payload).status_code == 200
        payload["features"][CATEGORICAL[0]] = None
        assert client.post("/predict", json=payload).status_code == 200


@pytest.mark.parametrize("field", ["PAY_5", "PAY_6"])
def test_in_range_unseen_category_warns_with_real_artifact(field):
    import json
    root = Path(__file__).resolve().parents[1]
    artifact = root / "artifacts" / "model.joblib"
    example = root / "data" / "example_request.json"
    if not artifact.exists() or not example.exists():
        pytest.skip("Run python -m src.train to generate the real artifact first")
    payload = json.loads(example.read_text())
    predictor = Predictor(artifact)
    assert predictor.training_ranges[field]["min"] < 1 < predictor.training_ranges[field]["max"]
    assert 1 not in predictor.training_categories[field]
    with TestClient(create_app(artifact)) as client:
        payload["features"][field] = 1
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        warnings = response.json()["warnings"]
        assert any("absent from training support" in warning and field in warning for warning in warnings)
        assert not any("Outside observed training range" in warning and field in warning for warning in warnings)
        payload["features"][field] = 0
        known = client.post("/predict", json=payload)
        assert known.status_code == 200
        assert not any("absent from training support" in warning and field in warning for warning in known.json()["warnings"])


def test_batch_preserves_order_and_matches_scoring(artifact, payload, tmp_path):
    import json
    from serving.predict_batch import score_file
    rows = [dict(payload, record_id=f"record-{index}") for index in [3, 1, 2]]
    source, target = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    metrics = score_file(source, target, Predictor(artifact))
    results = [json.loads(line) for line in target.read_text().splitlines()]
    assert [row["record_id"] for row in results] == [row["record_id"] for row in rows]
    assert all(row["risk_score"] == pytest.approx(0.3) for row in results)
    assert metrics["rows"] == 3 and metrics["records_per_second"] > 0


@pytest.mark.parametrize("bad_second", ["{}", "{malformed", "duplicate"])
def test_invalid_batch_never_publishes_partial_output(artifact, payload, tmp_path, bad_second):
    import json
    from serving.predict_batch import BatchInputError, score_file
    source, target = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    second = json.dumps(payload) if bad_second == "duplicate" else bad_second
    source.write_text(json.dumps(payload) + "\n" + second + "\n")
    target.write_text("previous valid output\n")
    with pytest.raises(BatchInputError):
        score_file(source, target, Predictor(artifact))
    assert target.read_text() == "previous valid output\n"
    assert not list(tmp_path.glob(".predictions-*"))


def test_batch_invalid_model_score_preserves_output_and_exits_four(artifact, payload, tmp_path, monkeypatch):
    import json
    from serving import predict_batch
    # Startup now detects broken artifacts. Simulate a subsequent runtime
    # scoring failure to exercise the separate exit-4/output-preservation path.
    predictor = Predictor(artifact)
    predictor.pipeline = InvalidScorePipeline()
    monkeypatch.setattr(predict_batch, "Predictor", lambda path: predictor)
    source, target = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    source.write_text(json.dumps(payload) + "\n")
    target.write_text("previous valid output\n")
    monkeypatch.setattr("sys.argv", ["predict_batch", str(source), str(target), "--artifact", str(artifact)])
    with pytest.raises(SystemExit) as error:
        predict_batch.main()
    assert error.value.code == 4
    assert target.read_text() == "previous valid output\n"


def test_batch_startup_canary_failure_exits_three(artifact, payload, tmp_path, monkeypatch):
    import json
    from serving import predict_batch
    bundle = joblib.load(artifact)
    bundle["pipeline"] = InvalidScorePipeline()
    joblib.dump(bundle, artifact)
    source, target = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    source.write_text(json.dumps(payload) + "\n")
    target.write_text("previous valid output\n")
    monkeypatch.setattr("sys.argv", ["predict_batch", str(source), str(target), "--artifact", str(artifact)])
    with pytest.raises(SystemExit) as error:
        predict_batch.main()
    assert error.value.code == 3
    assert target.read_text() == "previous valid output\n"


def test_batch_invalid_utf8_is_input_error_and_preserves_output(artifact, tmp_path, monkeypatch, capsys):
    import json
    from serving import predict_batch
    source, target = tmp_path / "input.jsonl", tmp_path / "output.jsonl"
    source.write_bytes(b"\xff\n")
    target.write_text("previous valid output\n")
    monkeypatch.setattr("sys.argv", ["predict_batch", str(source), str(target), "--artifact", str(artifact)])
    with pytest.raises(SystemExit) as error:
        predict_batch.main()
    assert error.value.code == 2
    failure = json.loads(capsys.readouterr().err)
    assert failure["event"] == "batch_rejected"
    assert failure["message"] == "Input must be UTF-8 encoded JSONL"
    assert target.read_text() == "previous valid output\n"
    assert not list(tmp_path.glob(".predictions-*"))
