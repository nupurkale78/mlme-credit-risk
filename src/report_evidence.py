"""Validate the recorded evidence used by the fixed submission report.

This is deliberately independent of the ML runtime: it never unpickles or fits a
model. These checks bind recorded outputs to the current artifact and reconcile
raw timings with their summaries; they do not certify experimental authenticity.
"""
import csv
import hashlib
import json
import math
from pathlib import Path


TOLERANCE = 1e-9
HELDOUT_SOURCE = (
    "1000 test rows sampled without replacement, seed42; targets and demographics excluded"
)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _finite_tree(value, field):
    if isinstance(value, float):
        _check(math.isfinite(value), f"{field} must contain only finite numbers")
    elif isinstance(value, dict):
        for key, item in value.items():
            _finite_tree(item, f"{field}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _finite_tree(item, f"{field}[{index}]")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        _check(key not in result, f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _read_json(path):
    try:
        result = json.loads(path.read_text(), object_pairs_hook=_unique_object)
        _check(isinstance(result, dict), "top level must be a JSON object")
        _finite_tree(result, path.name)
        return result
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid report evidence {path.name}: {exc}") from exc


def _number(value, field, positive=False):
    _check(type(value) in (int, float), f"{field} must be a finite number")
    _check(math.isfinite(value), f"{field} must be a finite number")
    _check(value > 0 if positive else value >= 0,
           f"{field} must be {'positive' if positive else 'nonnegative'}")
    return value


def _integer(value, field, positive=False):
    _check(type(value) is int, f"{field} must be an integer")
    return _number(value, field, positive=positive)


def _close(actual, expected, field):
    _number(actual, field)
    _check(math.isclose(actual, expected, rel_tol=TOLERANCE, abs_tol=TOLERANCE),
           f"{field} does not match recomputed evidence: {actual!r} != {expected!r}")


def _percentile(values, percentile):
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _latencies(recorded, values, field):
    if not values:
        _check(recorded is None, f"{field} must be null when no requests succeeded")
        return
    _check(isinstance(recorded, dict), f"{field} must contain latency percentiles")
    _check(set(recorded) == {"p50_ms", "p95_ms", "p99_ms"},
           f"{field} must contain p50_ms, p95_ms and p99_ms")
    for percentile in (50, 95, 99):
        _close(recorded[f"p{percentile}_ms"], _percentile(values, percentile),
               f"{field}.p{percentile}_ms")


def _same_metrics(actual, expected, field):
    _check(isinstance(actual, dict) and set(actual) == set(expected),
           f"{field} metric fields differ from original validation")
    for key, value in expected.items():
        if isinstance(value, dict):
            _same_metrics(actual[key], value, f"{field}.{key}")
        elif type(value) is float:
            _close(actual[key], value, f"{field}.{key}")
        else:
            _check(type(actual[key]) is type(value) and actual[key] == value,
                   f"{field}.{key} differs from original validation")


def _read_timings(path):
    try:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            expected = ["concurrency", "request_index", "latency_ms", "status", "error"]
            _check(reader.fieldnames == expected,
                   "benchmark.csv must contain the recorded timing columns exactly")
            rows = []
            for line, row in enumerate(reader, start=2):
                field = f"benchmark.csv line {line}"
                _check(None not in row and all(value is not None for value in row.values()),
                       f"{field} has missing or extra columns")
                parsed = {key: int(row[key]) for key in ("concurrency", "request_index", "status")}
                parsed["latency_ms"] = _number(float(row["latency_ms"]), f"{field}.latency_ms")
                parsed["error"] = row["error"]
                status = parsed["status"]
                _check(status == 0 or 100 <= status <= 599, f"{field} has invalid HTTP status")
                _check(bool(row["error"]) or status == 200,
                       f"{field} marks a non-200 response as successful")
                rows.append(parsed)
            return rows
    except (OSError, ValueError) as exc:
        raise ValueError(f"Invalid report evidence benchmark.csv: {exc}") from exc


def _report_settings(benchmark):
    """Report-specific constraints; the benchmark CLI permits other experiments."""
    _check(benchmark["transport"] == "asgi", "Report requires an ASGI benchmark; HTTP evidence changes the measurement boundary")
    _check(isinstance(benchmark["phases"], list), "benchmark.phases must be a list")
    _check([phase["concurrency"] for phase in benchmark["phases"]] == [1, 8],
           "Report requires benchmark concurrency phases [1, 8] in that order")
    _check(benchmark["distinct_payloads"] == 1000,
           "Report requires 1000 distinct held-out benchmark payloads")
    _check(benchmark["payload_source"] == HELDOUT_SOURCE,
           "Report requires the deterministic held-out benchmark payload source")
    _integer(benchmark["warmup_per_phase"], "benchmark.warmup_per_phase")
    for phase in benchmark["phases"]:
        _check(phase["requests"] == 1000, "Report requires 1000 requests per benchmark phase for its p99 discussion")
    _check(isinstance(benchmark.get("batch"), dict), "Report requires batch benchmark evidence")
    _check(isinstance(benchmark["batch"].get("sizes"), list) and benchmark["batch"]["sizes"],
           "Report requires at least one batch benchmark size")
    for size in benchmark["batch"]["sizes"]:
        _check(isinstance(size["runs"], list) and len(size["runs"]) == 5,
               "Report requires five timed batch runs per size")


def _benchmark_statistics(benchmark, rows, model_version, artifact_digest):
    grouped = {1: [], 8: []}
    for row in rows:
        _check(row["concurrency"] in grouped, "benchmark.csv contains an unrecorded concurrency phase")
        grouped[row["concurrency"]].append(row)
    for phase in benchmark["phases"]:
        concurrency = _integer(phase["concurrency"], "benchmark.concurrency", positive=True)
        field = f"benchmark phase concurrency={concurrency}"
        count = _integer(phase["requests"], f"{field}.requests", positive=True)
        raw = grouped[concurrency]
        _check(len(raw) == count, f"{field} raw CSV row count differs from requests")
        _check(sorted(row["request_index"] for row in raw) == list(range(count)),
               f"{field} raw request indexes must cover 0..{count - 1} exactly once")
        successful = [row["latency_ms"] for row in raw if not row["error"]]
        errors = count - len(successful)
        for key, expected in (("successful_requests", len(successful)), ("errors", errors)):
            _integer(phase[key], f"{field}.{key}")
            _check(phase[key] == expected, f"{field}.{key} differs from raw CSV outcomes")
        elapsed = _number(phase["elapsed_seconds"], f"{field}.elapsed_seconds", positive=True)
        _close(phase["error_rate"], errors / count, f"{field}.error_rate")
        _close(phase["requests_per_second"], count / elapsed, f"{field}.requests_per_second")
        _close(phase["successful_requests_per_second"], len(successful) / elapsed,
               f"{field}.successful_requests_per_second")
        _latencies(phase["all_requests"], [row["latency_ms"] for row in raw], f"{field}.all_requests")
        _latencies(phase["success_latency"], successful, f"{field}.success_latency")

    batch = benchmark["batch"]
    _check(batch["artifact_sha256"] == artifact_digest, "benchmark.batch.artifact_sha256 differs from current artifact")
    _check(batch["model_version"] == model_version, "benchmark.batch.model_version differs from training metadata")
    seen = set()
    for size in batch["sizes"]:
        count = _integer(size["records"], "benchmark.batch.records", positive=True)
        _check(count not in seen, "benchmark.batch has duplicate record sizes")
        seen.add(count)
        field = f"benchmark.batch records={count}"
        rates, elapsed_ms = [], []
        for index, run in enumerate(size["runs"]):
            run_field = f"{field} run={index}"
            _integer(run["rows"], f"{run_field}.rows", positive=True)
            _check(run["rows"] == count, f"{run_field}.rows differs from batch size")
            _check(run["model_version"] == model_version, f"{run_field}.model_version differs from training metadata")
            _check(run["event"] == "batch_completed", f"{run_field} was not a completed batch")
            elapsed = _number(run["elapsed_seconds"], f"{run_field}.elapsed_seconds", positive=True)
            _close(run["records_per_second"], count / elapsed, f"{run_field}.records_per_second")
            rates.append(run["records_per_second"])
            elapsed_ms.append(elapsed * 1000)
        _close(size["median_records_per_second"], _percentile(rates, 50), f"{field}.median_records_per_second")
        _latencies(size["elapsed_ms"], elapsed_ms, f"{field}.elapsed_ms")


def _validate(root):
    metrics = _read_json(root / "results/training_metrics.json")
    selection = _read_json(root / "results/training_selection.json")
    metadata = _read_json(root / "artifacts/metadata.json")
    benchmark = _read_json(root / "results/benchmark.json")
    robustness = _read_json(root / "results/robustness.json")
    try:
        artifact_digest = hashlib.sha256((root / "artifacts/model.joblib").read_bytes()).hexdigest()
        selection_digest = hashlib.sha256((root / "results/training_selection.json").read_bytes()).hexdigest()
    except OSError as exc:
        raise ValueError(f"Cannot read report evidence: {exc}") from exc
    for name, evidence in (("metadata", metadata), ("benchmark", benchmark), ("robustness", robustness)):
        _check(evidence["artifact_sha256"] == artifact_digest,
               f"{name}.artifact_sha256 differs from current artifacts/model.joblib")
    _check(robustness["selection_sha256"] == selection_digest,
           "robustness.selection_sha256 differs from frozen training_selection.json")
    _check(metrics["selection"] == selection, "training_metrics.selection differs from frozen training_selection.json")
    for key, value in selection.items():
        _check(metadata[key] == value, f"metadata.{key} differs from frozen selection")
    selected = selection["selected_model"]
    threshold = _number(selection["threshold"], "selection.threshold")
    _check(selection["test_used_for_selection"] is False, "Frozen selection must not use test data")
    configuration = selection["fit_configuration"]
    digest = hashlib.sha256(json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    _check(selection["fit_configuration_sha256"] == digest,
           "selection.fit_configuration_sha256 differs from recorded fit configuration")
    _check(configuration["feature_names"] == metadata["feature_names"], "metadata feature order differs from frozen fit configuration")
    for name, evidence in (("training_metrics.audit", metrics["audit"]),
                           ("selection.fit_configuration", configuration), ("robustness", robustness)):
        _check(evidence["dataset_sha256"] == metadata["dataset_sha256"], f"{name}.dataset_sha256 differs from training metadata")
    for name, evidence in (("benchmark", benchmark), ("robustness", robustness)):
        _check(evidence["model_version"] == metadata["model_version"], f"{name}.model_version differs from training metadata")
    _check(robustness["selected_model"] == selected, "robustness.selected_model differs from frozen selection")
    _check(robustness["threshold"] == threshold, "robustness.threshold differs from frozen selection")
    for partition in ("validation", "test"):
        for name in selection["candidate_names"]:
            _check(metrics[partition][name]["threshold"] == selection["thresholds"][name],
                   f"training_metrics.{partition}.{name}.threshold differs from frozen selection")
    _check(selection["thresholds"][selected] == threshold, "Selected threshold differs from candidate threshold")

    baseline = metrics["validation"][selected]
    _check(robustness["partition"] == "validation", "Robustness evidence must use the validation partition")
    _check(robustness["model_or_threshold_updated"] is False, "Robustness evidence changed model or threshold")
    _check(type(robustness["test_rows_scored"]) is int and robustness["test_rows_scored"] == 0,
           "Robustness evidence must not score test rows")
    _check(robustness["n"] == baseline["n"], "Robustness row count differs from original validation")
    _check(robustness["seed"] == configuration["seed"], "Robustness seed differs from frozen fit configuration")
    scenarios = robustness["scenarios"]
    for name in ("complete", "random_1_null_per_row", "random_3_null_per_row", "PAY_0_null", "latest_month_triplet_null"):
        scenario = scenarios[name]
        _check(scenario["metrics"]["threshold"] == threshold, f"robustness.{name} threshold differs from frozen selection")
        _check(scenario["metrics"]["n"] == baseline["n"], f"robustness.{name} row count differs from original validation")
    complete = scenarios["complete"]
    _same_metrics(complete["metrics"], baseline, "robustness.scenarios.complete")
    for key in ("missing_cells", "nulls_per_row", "mean_absolute_score_change", "p95_absolute_score_change",
                "decision_flips", "decision_flip_rate", "new_review_flags", "removed_review_flags"):
        _check(complete[key] == 0, f"robustness.scenarios.complete.{key} must be zero")
    _check(all(count == 0 for count in complete["missing_count_by_feature"].values()),
           "robustness.scenarios.complete contains missing features")
    importance = robustness["permutation_importance"]
    _check(importance["repetitions"] == 5 and all(len(item["ap_decreases"]) == 5 for item in importance["features"]),
           "Report requires five permutation shuffles per feature")

    _report_settings(benchmark)
    rows = _read_timings(root / "results/benchmark.csv")
    _benchmark_statistics(benchmark, rows, metadata["model_version"], artifact_digest)
    return {"artifact_sha256": artifact_digest, "selection_sha256": selection_digest,
            "model_version": metadata["model_version"], "selected_model": selected,
            "threshold": threshold, "benchmark_requests": len(rows),
            "benchmark_errors": sum(phase["errors"] for phase in benchmark["phases"]),
            "robustness_validation_rows": robustness["n"]}


def validate_report_evidence(root: Path) -> dict:
    """Raise a descriptive ValueError before building a report from mixed evidence."""
    try:
        return _validate(Path(root))
    except KeyError as exc:
        raise ValueError(f"Report evidence is missing required field {exc.args[0]!r}") from exc
    except (TypeError, IndexError, AttributeError, OverflowError) as exc:
        raise ValueError(f"Report evidence has an invalid field type or structure: {exc}") from exc
