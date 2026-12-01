"""Measure HTTP round trips or in-process ASGI, optionally with batch scoring.

python -m serving.benchmark --requests 1000 --concurrency 1 8
Warm-up is excluded. A closed-loop workload measures observed throughput,
not saturation capacity or an offered-rate service-level guarantee.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from serving.schemas import PredictResponse
from src.config import ROOT


def percentiles(values):
    if not values:
        return None
    return {f"p{p}_ms": float(np.percentile(values, p)) for p in (50, 95, 99)}


def run_phase(client, url, payloads, count, concurrency, model_version=None):
    def request_one(index):
        payload = dict(payloads[index % len(payloads)])
        payload["record_id"] = f"benchmark-{concurrency}-{index}"
        started = perf_counter()
        try:
            response = client.post(url + "/predict", json=payload)
            status = response.status_code
            error = "" if status == 200 else f"HTTP_{status}"
            if status == 200:
                try:
                    prediction = PredictResponse.model_validate(response.json(), strict=True)
                    if (prediction.record_id != payload["record_id"]
                            or (model_version is not None and prediction.model_version != model_version)
                            or prediction.flag_for_review != (prediction.risk_score >= prediction.threshold)):
                        raise ValueError("Response does not match the request or decision contract")
                except (ValueError, TypeError):
                    error = "INVALID_RESPONSE"
        except Exception as exc:
            status, error = 0, type(exc).__name__
        return {"concurrency": concurrency, "request_index": index,
                "latency_ms": (perf_counter() - started) * 1000,
                "status": status, "error": error}

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        rows = list(pool.map(request_one, range(count)))
    elapsed = perf_counter() - start
    successful = [row["latency_ms"] for row in rows if not row["error"]]
    summary = {"requests": count, "concurrency": concurrency, "elapsed_seconds": elapsed,
               "successful_requests": len(successful), "errors": count - len(successful),
               "error_rate": (count - len(successful)) / count,
               "requests_per_second": count / elapsed,
               "successful_requests_per_second": len(successful) / elapsed,
               "all_requests": percentiles([row["latency_ms"] for row in rows]),
               "success_latency": percentiles(successful)}
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--transport", choices=["http", "asgi"], default="http")
    parser.add_argument("--artifact", type=Path,
                        default=Path(os.environ.get("MODEL_PATH", ROOT / "artifacts" / "model.joblib")),
                        help="Trusted artifact for ASGI and batch; defaults to MODEL_PATH or artifacts/model.joblib")
    parser.add_argument("--batch", action="store_true", help="With ASGI, also measure the same artifact through validated JSONL scoring")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--payloads", type=Path, default=Path("data/example_request.json"))
    parser.add_argument("--heldout", action="store_true", help="Use 1000 deterministic held-out predictor records; labels are never sent")
    parser.add_argument("--output", type=Path, default=Path("results/benchmark"))
    args = parser.parse_args()
    if args.requests < 100 or args.warmup < 0 or any(c < 1 for c in args.concurrency):
        parser.error("Use at least 100 requests, nonnegative warm-up, and positive concurrency")
    if args.batch and args.transport != "asgi":
        parser.error("--batch requires --transport asgi so API and batch use the same verified artifact; measure HTTP separately")
    if args.heldout:
        import pandas as pd
        from src.config import FEATURES
        from src.data_pipeline import load_data
        frame = load_data()
        manifest = pd.read_csv(ROOT / "data" / "split_manifest.csv")
        ids = manifest.loc[manifest["split"] == "test", "record_id"]
        heldout = frame.loc[frame["ID"].isin(ids)].sample(frac=1, random_state=42)
        payloads = [{"record_id": f"benchmark-source-{int(row['ID'])}",
                     "features": {name: int(row[name]) for name in FEATURES}}
                    for _, row in heldout.iterrows()]
    else:
        raw = args.payloads.read_text()
        payloads = [json.loads(line) for line in raw.splitlines() if line.strip()] if args.payloads.suffix == ".jsonl" else [json.loads(raw)]
    if not payloads:
        parser.error("At least one payload is required")
    all_payloads = payloads
    payloads = payloads[:1000]
    result = {"measured_at_utc": datetime.now(timezone.utc).isoformat(), "url": args.url, "transport": args.transport,
              "warmup_per_phase": args.warmup, "distinct_payloads": len(payloads),
              "payload_source": "1000 test rows sampled without replacement, seed42; targets and demographics excluded" if args.heldout else str(args.payloads),
              "payload_bytes_min_max": [min(len(json.dumps(p).encode()) for p in payloads), max(len(json.dumps(p).encode()) for p in payloads)],
              "workload": ("closed-loop HTTP/1.1 keep-alive; latency includes client serialization, loopback transport, validation, inference, response parsing and contract checks" if args.transport == "http" else "closed-loop in-process ASGI via TestClient; includes serialization, routing, validation, thread dispatch, inference, response parsing and contract checks; excludes TCP, TLS, proxy and network"),
              "percentile_method": "numpy.percentile linear interpolation; all attempts and successful attempts reported separately",
              "environment": {"platform": platform.platform(), "machine": platform.machine(),
                              "logical_cpus": os.cpu_count(), "python": sys.version,
                              "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                              "packages": {p: importlib.metadata.version(p) for p in ["numpy", "httpx", "fastapi", "scikit-learn"]}},
              "phases": []}
    all_rows = []
    if args.transport == "http":
        client_context = httpx.Client(timeout=15, limits=httpx.Limits(max_connections=max(args.concurrency), max_keepalive_connections=max(args.concurrency)))
    else:
        from fastapi.testclient import TestClient
        from serving.app import create_app
        result["artifact_sha256"] = hashlib.sha256(args.artifact.read_bytes()).hexdigest()
        client_context = TestClient(create_app(args.artifact))
        args.url = "http://testserver"
        result["url"] = args.url
    with client_context as client:
        ready = client.get(args.url + "/ready")
        ready.raise_for_status()
        result["model_version"] = ready.json()["model_version"]
        for concurrency in args.concurrency:
            for index in range(args.warmup):
                response = client.post(args.url + "/predict", json=payloads[index % len(payloads)])
                response.raise_for_status()
            summary, rows = run_phase(client, args.url, payloads, args.requests, concurrency,
                                      model_version=result["model_version"])
            result["phases"].append(summary)
            all_rows.extend(rows)
    if args.batch:
        from serving.predictor import Predictor
        from serving.predict_batch import score_file
        predictor = Predictor(args.artifact)
        if predictor.model_version != result["model_version"]:
            raise RuntimeError("Artifact changed between API and batch measurements")
        result["batch"] = {"artifact_sha256": result["artifact_sha256"],
                           "model_version": predictor.model_version,
                           "method": "one warm-up then five runs per size; includes JSONL read, validation, vectorized inference, response serialization, fsync and atomic replace; excludes process start and artifact load", "sizes": []}
        with tempfile.TemporaryDirectory(prefix="mlme-benchmark-") as temporary:
            input_path, output_path = Path(temporary) / "input.jsonl", Path(temporary) / "output.jsonl"
            for size in sorted(set([min(1000, len(all_payloads)), len(all_payloads)])):
                input_path.write_text("".join(json.dumps(payload) + "\n" for payload in all_payloads[:size]))
                score_file(input_path, output_path, predictor)
                runs = [score_file(input_path, output_path, predictor) for _ in range(5)]
                result["batch"]["sizes"].append({"records": size, "runs": runs,
                    "median_records_per_second": float(np.median([run["records_per_second"] for run in runs])),
                    "elapsed_ms": percentiles([run["elapsed_seconds"] * 1000 for run in runs])})
    if args.transport == "asgi" and hashlib.sha256(args.artifact.read_bytes()).hexdigest() != result["artifact_sha256"]:
        raise RuntimeError("Artifact changed during measurement; benchmark evidence was not published")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    with args.output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)
    print(json.dumps(result, indent=2))
    if any(phase["errors"] for phase in result["phases"]):
        raise SystemExit("Benchmark completed with failed requests; see recorded results")


if __name__ == "__main__":
    main()
