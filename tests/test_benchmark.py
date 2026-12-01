"""Benchmark evidence must identify one artifact and count valid responses."""
import hashlib
import json
import sys

import httpx
import joblib
import numpy as np
import pytest

from serving import benchmark
from src.config import FEATURES


class BenchmarkPipeline:
    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        return np.tile([0.7, 0.3], (len(frame), 1))


@pytest.fixture
def inputs(tmp_path):
    artifact = tmp_path / "custom.joblib"
    joblib.dump({"pipeline": BenchmarkPipeline(), "feature_names": FEATURES,
                 "threshold": 0.25, "model_version": "benchmark-custom"}, artifact)
    payload = tmp_path / "request.json"
    payload.write_text(json.dumps({
        "record_id": "example", "features": {
            feature: 10000 if feature == "LIMIT_BAL" else 0 for feature in FEATURES
        },
    }))
    return artifact, payload, tmp_path / "measurement"


@pytest.mark.parametrize("artifact_source", ["argument", "environment"])
def test_asgi_and_batch_use_the_same_selected_artifact(inputs, monkeypatch, artifact_source):
    artifact, payload, output = inputs
    argv = ["benchmark", "--transport", "asgi", "--batch", "--requests", "100",
            "--warmup", "0", "--concurrency", "1", "--payloads", str(payload),
            "--output", str(output)]
    if artifact_source == "argument":
        monkeypatch.setenv("MODEL_PATH", str(artifact.parent / "unavailable.joblib"))
        argv.extend(["--artifact", str(artifact)])
    else:
        monkeypatch.setenv("MODEL_PATH", str(artifact))
    monkeypatch.setattr(sys, "argv", argv)
    benchmark.main()

    recorded = json.loads(output.with_suffix(".json").read_text())
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert recorded["model_version"] == recorded["batch"]["model_version"] == "benchmark-custom"
    assert recorded["artifact_sha256"] == recorded["batch"]["artifact_sha256"] == digest
    assert recorded["phases"][0]["successful_requests"] == 100
    assert all(run["model_version"] == "benchmark-custom"
               for size in recorded["batch"]["sizes"] for run in size["runs"])


def test_http_batch_rejected_before_measurement(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["benchmark", "--transport", "http", "--batch"])
    with pytest.raises(SystemExit) as exc:
        benchmark.main()
    assert exc.value.code == 2
    assert "API and batch use the same verified artifact" in capsys.readouterr().err


def test_artifact_replacement_does_not_publish_mixed_evidence(inputs, monkeypatch):
    artifact, payload, output = inputs
    output.with_suffix(".json").write_text("previous evidence")
    output.with_suffix(".csv").write_text("previous timings")
    monkeypatch.setattr(sys, "argv", [
        "benchmark", "--transport", "asgi", "--artifact", str(artifact),
        "--requests", "100", "--warmup", "0", "--concurrency", "1",
        "--payloads", str(payload), "--output", str(output),
    ])
    original = benchmark.run_phase

    def replace_after_phase(*args, **kwargs):
        result = original(*args, **kwargs)
        bundle = joblib.load(artifact)
        bundle["threshold"] = 0.8  # Same version string, different artifact bytes.
        joblib.dump(bundle, artifact)
        return result

    monkeypatch.setattr(benchmark, "run_phase", replace_after_phase)
    with pytest.raises(RuntimeError, match="Artifact changed during measurement"):
        benchmark.main()
    assert output.with_suffix(".json").read_text() == "previous evidence"
    assert output.with_suffix(".csv").read_text() == "previous timings"


@pytest.mark.parametrize("invalid", [
    {"risk_score": None}, {"record_id": "wrong-request"},
    {"model_version": "different-model"}, {"flag_for_review": False},
    {"risk_score": "0.3"}, {"flag_for_review": 1},
])
def test_http_200_with_invalid_prediction_is_a_failed_request(invalid):
    class Client:
        def post(self, url, json):
            prediction = {"record_id": json["record_id"], "risk_score": 0.3,
                          "threshold": 0.25, "flag_for_review": True,
                          "model_version": "expected-model", "warnings": []}
            prediction.update(invalid)
            return httpx.Response(200, json=prediction)

    summary, rows = benchmark.run_phase(Client(), "http://example.test", [{}], 3, 2,
                                        model_version="expected-model")
    assert summary["successful_requests"] == 0
    assert summary["errors"] == 3
    assert summary["success_latency"] is None
    assert all(row["status"] == 200 and row["error"] == "INVALID_RESPONSE" for row in rows)
