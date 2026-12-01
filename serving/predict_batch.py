"""Validated JSONL batch scoring with atomic output and ordered record IDs.

python -m serving.predict_batch data/input.jsonl results/predictions.jsonl
Exit 2: bad input; 3: artifact unavailable; 4: scoring/output failure.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from serving.predictor import Predictor
from serving.schemas import PredictRequest


class BatchInputError(ValueError):
    """Input failed validation before any output was published."""


def score_file(input_path, output_path, predictor):
    """Validate the entire file before scoring; never publish partial output."""
    started = perf_counter()
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise BatchInputError("Input and output paths must differ")
    records, ids = [], set()
    try:
        with input_path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if len(line) > 256_000:
                    raise BatchInputError(f"Line {line_number}: exceeds maximum record length")
                if not line.strip():
                    raise BatchInputError(f"Line {line_number}: blank records are not allowed")
                try:
                    record = PredictRequest.model_validate_json(line)
                except Exception as exc:
                    raise BatchInputError(f"Line {line_number}: invalid record ({type(exc).__name__})") from exc
                if record.record_id in ids:
                    raise BatchInputError(f"Line {line_number}: duplicate record ID")
                ids.add(record.record_id)
                records.append(record)
                if len(records) > 100_000:
                    raise BatchInputError("Maximum 100000 records per file")
    except UnicodeDecodeError as exc:
        raise BatchInputError("Input must be UTF-8 encoded JSONL") from exc
    if not records:
        raise BatchInputError("Input file is empty")
    results = predictor.predict_many(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_path.parent, prefix=".predictions-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            for result in results:
                stream.write(result.model_dump_json() + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, output_path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    elapsed = perf_counter() - started
    return {"event": "batch_completed", "rows": len(results), "elapsed_seconds": elapsed,
            "records_per_second": len(results) / elapsed, "model_version": predictor.model_version}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--artifact", type=Path, default=Path("artifacts/model.joblib"))
    args = parser.parse_args()
    try:
        predictor = Predictor(args.artifact)
    except Exception as exc:
        print(json.dumps({"event": "model_load_failed", "error_type": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(3)
    try:
        metrics = score_file(args.input, args.output, predictor)
    except (BatchInputError, FileNotFoundError) as exc:
        print(json.dumps({"event": "batch_rejected", "message": str(exc)}), file=sys.stderr)
        raise SystemExit(2)
    except Exception as exc:
        print(json.dumps({"event": "batch_failed", "error_type": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(4)
    print(json.dumps(metrics), file=sys.stderr)


if __name__ == "__main__":
    main()
