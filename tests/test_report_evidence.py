"""Independent, synthetic evidence fixtures: no current model or ML runtime needed."""
import copy
import csv
import hashlib
import json

import pytest

from src.report_evidence import validate_report_evidence


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def update_json(root, relative, change):
    path = root / relative
    data = json.loads(path.read_text())
    change(data)
    write_json(path, data)


def update_csv(root, change):
    path = root / "results/benchmark.csv"
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    change(rows)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def evidence(tmp_path):
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "results").mkdir()
    artifact = b"synthetic artifact bytes: deliberately not a pickle"
    (tmp_path / "artifacts/model.joblib").write_bytes(artifact)
    artifact_sha = hashlib.sha256(artifact).hexdigest()
    configuration = {"seed": 42, "feature_names": ["PAY_0"], "dataset_sha256": "dataset-digest"}
    selection = {
        "selected_model": "model-a", "threshold": 0.4,
        "candidate_names": ["model-a"], "thresholds": {"model-a": 0.4},
        "test_used_for_selection": False, "fit_configuration": configuration,
        "fit_configuration_sha256": hashlib.sha256(json.dumps(
            configuration, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
    }
    write_json(tmp_path / "results/training_selection.json", selection)
    metadata = {**selection, "artifact_sha256": artifact_sha, "model_version": "v1",
                "dataset_sha256": "dataset-digest", "feature_names": ["PAY_0"]}
    write_json(tmp_path / "artifacts/metadata.json", metadata)
    baseline = {"n": 4, "threshold": 0.4, "average_precision": 0.75,
                "recall": 0.5, "confusion_matrix": {"tp": 1, "tn": 2, "fp": 0, "fn": 1}}
    metrics = {"selection": selection, "audit": {"dataset_sha256": "dataset-digest"},
               "validation": {"model-a": baseline}, "test": {"model-a": baseline}}
    write_json(tmp_path / "results/training_metrics.json", metrics)
    complete = {
        "metrics": baseline, "missing_cells": 0, "nulls_per_row": 0,
        "mean_absolute_score_change": 0.0, "p95_absolute_score_change": 0.0,
        "decision_flips": 0, "decision_flip_rate": 0.0, "new_review_flags": 0,
        "removed_review_flags": 0, "missing_count_by_feature": {"PAY_0": 0},
    }
    robustness = {
        "artifact_sha256": artifact_sha,
        "selection_sha256": hashlib.sha256((tmp_path / "results/training_selection.json").read_bytes()).hexdigest(),
        "dataset_sha256": "dataset-digest", "model_version": "v1", "selected_model": "model-a",
        "threshold": 0.4, "partition": "validation", "model_or_threshold_updated": False,
        "test_rows_scored": 0, "n": 4, "seed": 42,
        "scenarios": {name: copy.deepcopy(complete) for name in (
            "complete", "random_1_null_per_row", "random_3_null_per_row",
            "PAY_0_null", "latest_month_triplet_null")},
        "permutation_importance": {"repetitions": 5, "features": [
            {"feature": "PAY_0", "ap_decreases": [0.1] * 5}]},
    }
    write_json(tmp_path / "results/robustness.json", robustness)
    benchmark = {
        "artifact_sha256": artifact_sha, "model_version": "v1", "transport": "asgi",
        "warmup_per_phase": 50, "distinct_payloads": 1000,
        "payload_source": "1000 test rows sampled without replacement, seed42; targets and demographics excluded",
        "phases": [], "batch": {"artifact_sha256": artifact_sha, "model_version": "v1", "sizes": [{
            "records": 1000, "runs": [
                {"event": "batch_completed", "rows": 1000, "model_version": "v1",
                 "elapsed_seconds": seconds, "records_per_second": 1000 / seconds}
                for seconds in range(1, 6)],
            "median_records_per_second": 1000 / 3,
            "elapsed_ms": {"p50_ms": 3000.0, "p95_ms": 4800.0, "p99_ms": 4960.0},
        }]},
    }
    rows = []
    # Uniform 1..1000 timings have known linear percentile values. The second
    # phase scales all timings by eight so accidental grouping cannot pass.
    for concurrency in (1, 8):
        latency = {"p50_ms": 500.5 * concurrency,
                   "p95_ms": 950.05 * concurrency, "p99_ms": 990.01 * concurrency}
        benchmark["phases"].append({
            "concurrency": concurrency, "requests": 1000, "elapsed_seconds": 500.5,
            "successful_requests": 1000, "errors": 0, "error_rate": 0.0,
            "requests_per_second": 1000 / 500.5,
            "successful_requests_per_second": 1000 / 500.5,
            "all_requests": latency, "success_latency": copy.deepcopy(latency),
        })
        rows.extend({"concurrency": concurrency, "request_index": index,
                     "latency_ms": (index + 1) * concurrency, "status": 200, "error": ""}
                    for index in range(1000))
    write_json(tmp_path / "results/benchmark.json", benchmark)
    with (tmp_path / "results/benchmark.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return tmp_path


def test_valid_evidence_is_checked_without_loading_or_changing_artifact(evidence):
    before = {path: path.read_bytes() for path in evidence.rglob("*") if path.is_file()}
    result = validate_report_evidence(evidence)
    assert result["selected_model"] == "model-a"
    assert result["benchmark_requests"] == 2000
    assert result["benchmark_errors"] == 0
    assert result["robustness_validation_rows"] == 4
    assert before == {path: path.read_bytes() for path in before}


@pytest.mark.parametrize("relative", [
    "artifacts/metadata.json", "results/benchmark.json", "results/robustness.json",
])
def test_artifact_provenance_rejects_stale_output(evidence, relative):
    update_json(evidence, relative, lambda data: data.update(artifact_sha256="stale-artifact"))
    with pytest.raises(ValueError, match="artifact_sha256 differs"):
        validate_report_evidence(evidence)


def test_replaced_artifact_is_rejected_even_when_all_json_still_agrees(evidence):
    (evidence / "artifacts/model.joblib").write_bytes(b"new model with the same version string")
    with pytest.raises(ValueError, match="metadata.artifact_sha256 differs"):
        validate_report_evidence(evidence)


@pytest.mark.parametrize("relative,change,message", [
    ("results/training_metrics.json", lambda data: data["selection"].update(threshold=0.6), "training_metrics.selection"),
    ("artifacts/metadata.json", lambda data: data.update(threshold=0.6), "metadata.threshold"),
    ("results/robustness.json", lambda data: data.update(selection_sha256="stale"), "selection_sha256"),
    ("results/robustness.json", lambda data: data.update(selected_model="model-b"), "selected_model"),
    ("results/robustness.json", lambda data: data.update(threshold=0.6), "robustness.threshold"),
    ("results/benchmark.json", lambda data: data.update(model_version="v2"), "benchmark.model_version"),
    ("results/benchmark.json", lambda data: data["batch"].update(artifact_sha256="stale"), "batch.artifact_sha256"),
    ("results/benchmark.json", lambda data: data["batch"]["sizes"][0]["runs"][0].update(model_version="v2"), "run=0.model_version"),
    ("results/training_metrics.json", lambda data: data["test"]["model-a"].update(threshold=0.6), "test.model-a.threshold"),
])
def test_mixed_model_or_selection_evidence_is_rejected(evidence, relative, change, message):
    update_json(evidence, relative, change)
    with pytest.raises(ValueError, match=message):
        validate_report_evidence(evidence)


@pytest.mark.parametrize("change,message", [
    (lambda data: data.update(transport="http"), "ASGI"),
    (lambda data: data["phases"].reverse(), "concurrency phases"),
    (lambda data: data["phases"].append(copy.deepcopy(data["phases"][0])), "concurrency phases"),
    (lambda data: data["phases"][0].update(requests=100), "1000 requests"),
    (lambda data: data.update(distinct_payloads=1), "1000 distinct"),
    (lambda data: data.update(payload_source="data/example_request.json"), "held-out.*source"),
    (lambda data: data.pop("batch"), "batch benchmark evidence"),
    (lambda data: data["batch"]["sizes"][0]["runs"].pop(), "five timed batch"),
])
def test_other_valid_benchmark_settings_cannot_be_misrepresented_by_report(evidence, change, message):
    update_json(evidence, "results/benchmark.json", change)
    with pytest.raises(ValueError, match=message):
        validate_report_evidence(evidence)


@pytest.mark.parametrize("change,message", [
    (lambda rows: rows.pop(), "raw CSV row count"),
    (lambda rows: rows[1].update(request_index="0"), "indexes"),
    (lambda rows: rows[500].update(latency_ms="100000"), "all_requests.p50_ms"),
    (lambda rows: rows[0].update(latency_ms="nan"), "finite"),
    (lambda rows: rows[0].update(latency_ms="-1"), "nonnegative"),
    (lambda rows: rows[0].update(status="503"), "non-200.*successful"),
    (lambda rows: rows[0].update(error="INVALID_RESPONSE"), "successful_requests"),
    (lambda rows: rows[0].update(concurrency="2"), "unrecorded concurrency"),
])
def test_corrupted_raw_timings_are_rejected(evidence, change, message):
    update_csv(evidence, change)
    with pytest.raises(ValueError, match=message):
        validate_report_evidence(evidence)


@pytest.mark.parametrize("change,message", [
    (lambda data: data["phases"][0]["all_requests"].update(p99_ms=999), "all_requests.p99_ms"),
    (lambda data: data["phases"][0]["success_latency"].update(p50_ms=499), "success_latency.p50_ms"),
    (lambda data: data["phases"][0].update(error_rate=0.1), "error_rate"),
    (lambda data: data["phases"][0].update(requests_per_second=123), "requests_per_second"),
    (lambda data: data["phases"][0].update(successful_requests_per_second=123), "successful_requests_per_second"),
    (lambda data: data["phases"][0].update(elapsed_seconds=0), "elapsed_seconds.*positive"),
    (lambda data: data["batch"]["sizes"][0].update(median_records_per_second=100), "median_records_per_second"),
    (lambda data: data["batch"]["sizes"][0]["runs"][0].update(records_per_second=100), "run=0.records_per_second"),
    (lambda data: data["batch"]["sizes"][0]["elapsed_ms"].update(p95_ms=5000), "elapsed_ms.p95_ms"),
])
def test_json_statistics_are_recomputed_from_raw_evidence(evidence, change, message):
    update_json(evidence, "results/benchmark.json", change)
    with pytest.raises(ValueError, match=message):
        validate_report_evidence(evidence)


@pytest.mark.parametrize("failures", [100, 1000])
def test_consistently_recorded_failures_remain_reportable(evidence, failures):
    def fail_rows(rows):
        for row in rows:
            if int(row["request_index"]) < failures:
                row.update(status="503", error="HTTP_503")

    def record_failures(data):
        for phase in data["phases"]:
            successful = 1000 - failures
            phase.update(successful_requests=successful, errors=failures,
                         error_rate=failures / 1000,
                         successful_requests_per_second=successful / 500.5)
            # Remaining timings are 101..1000 for 100 failures; these known
            # percentiles differ from the all-attempt distribution.
            scale = phase["concurrency"]
            phase["success_latency"] = None if not successful else {
                "p50_ms": 550.5 * scale, "p95_ms": 955.05 * scale,
                "p99_ms": 991.01 * scale}

    update_csv(evidence, fail_rows)
    update_json(evidence, "results/benchmark.json", record_failures)
    assert validate_report_evidence(evidence)["benchmark_errors"] == failures * 2


@pytest.mark.parametrize("change,message", [
    (lambda data: data["scenarios"]["complete"]["metrics"].update(average_precision=0.6), "complete.average_precision"),
    (lambda data: data["scenarios"]["complete"].update(decision_flips=1), "complete.decision_flips"),
    (lambda data: data.update(partition="test"), "validation partition"),
    (lambda data: data.update(test_rows_scored=1), "must not score test"),
    (lambda data: data.update(model_or_threshold_updated=True), "changed model or threshold"),
])
def test_robustness_cannot_be_stale_or_relabel_test_evidence(evidence, change, message):
    update_json(evidence, "results/robustness.json", change)
    with pytest.raises(ValueError, match=message):
        validate_report_evidence(evidence)


def test_nonfinite_numbers_anywhere_in_evidence_are_rejected(evidence):
    update_json(evidence, "results/training_metrics.json",
                lambda data: data.update(additional_metric=float("inf")))
    with pytest.raises(ValueError, match="training_metrics.json.additional_metric.*finite"):
        validate_report_evidence(evidence)


def test_missing_provenance_fails_clearly(evidence):
    update_json(evidence, "results/benchmark.json", lambda data: data.pop("artifact_sha256"))
    with pytest.raises(ValueError, match="missing required field 'artifact_sha256'"):
        validate_report_evidence(evidence)


def test_duplicate_json_fields_are_not_silently_overwritten(evidence):
    path = evidence / "results/benchmark.json"
    path.write_text(path.read_text().replace('"transport": "asgi",',
                                            '"transport": "http", "transport": "asgi",'))
    with pytest.raises(ValueError, match="duplicate JSON field 'transport'"):
        validate_report_evidence(evidence)
