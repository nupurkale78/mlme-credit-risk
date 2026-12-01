"""Compare numeric feature windows; data drift is not concept drift.

Run: python -m src.monitor --reference train_features.csv \
    --current current_features.csv --output results/drift.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def reference_edges(values: np.ndarray, bins: int = 10) -> np.ndarray:
    """Fit bins to reference values only, retaining open-ended tail bins."""
    if bins < 2:
        raise ValueError("bins must be at least 2")
    values = np.asarray(values, dtype=float)
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("bin fitting requires nonempty finite reference values")
    if np.min(values) == np.max(values):
        # A dedicated constant-value bin detects movement in either direction.
        value = values[0]
        interior = [np.nextafter(value, -np.inf), np.nextafter(value, np.inf)]
    else:
        interior = np.quantile(values, np.arange(1, bins) / bins)
    return np.unique(np.r_[-np.inf, interior, np.inf])


def population_stability_index(
    reference: np.ndarray, current: np.ndarray, edges: np.ndarray,
    pseudocount: float = 0.5,
) -> float:
    """PSI using normalized additive smoothing (natural logarithm)."""
    if pseudocount <= 0:
        raise ValueError("pseudocount must be positive")
    counts_ref = np.histogram(reference, bins=edges)[0].astype(float)
    counts_cur = np.histogram(current, bins=edges)[0].astype(float)
    p = (counts_ref + pseudocount) / (counts_ref.sum() + pseudocount * len(counts_ref))
    q = (counts_cur + pseudocount) / (counts_cur.sum() + pseudocount * len(counts_cur))
    return float(np.sum((q - p) * np.log(q / p)))


def _holm_adjust(pvalues: list[float]) -> list[float]:
    """Holm family-wise adjustment, provided as a diagnostic, not an alert rule."""
    order = np.argsort(pvalues)
    adjusted = [0.0] * len(pvalues)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, (len(pvalues) - rank) * pvalues[index]))
        adjusted[int(index)] = previous
    return adjusted


def compare_windows(
    reference: pd.DataFrame, current: pd.DataFrame,
    columns: list[str] | None = None, *, bins: int = 10, min_window: int = 500,
    psi_threshold: float = 0.2, ks_threshold: float = 0.1,
    null_rate_delta_threshold: float = 0.05,
) -> dict:
    """Generate an auditable, JSON-compatible report without changing a model."""
    if min_window < 2 or bins < 2:
        raise ValueError("min_window and bins must be at least 2")
    if psi_threshold <= 0 or not 0 < ks_threshold <= 1 or not 0 < null_rate_delta_threshold <= 1:
        raise ValueError("invalid monitoring threshold")
    columns = list(reference.select_dtypes(include="number").columns) if columns is None else columns
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("provide at least one unique numeric column")
    if not reference.columns.is_unique or not current.columns.is_unique:
        raise ValueError("duplicate column names are not supported")
    for frame_name, frame in [("reference", reference), ("current", current)]:
        missing = set(columns) - set(frame.columns)
        if missing:
            raise ValueError(f"{frame_name} is missing columns: {sorted(missing)}")
        for name in columns:
            if not pd.api.types.is_numeric_dtype(frame[name]):
                raise ValueError(f"{frame_name}.{name} must be numeric")
            if np.isinf(frame[name].to_numpy(dtype=float, na_value=np.nan)).any():
                raise ValueError(f"{frame_name}.{name} contains infinity")
    enough_rows = min(len(reference), len(current)) >= min_window
    result = {
        "schema_version": 1,
        "reference_rows": len(reference), "current_rows": len(current),
        "status": "ok" if enough_rows else "insufficient_window",
        "thresholds": {"min_window": min_window, "requested_quantile_bins": bins,
                       "psi": psi_threshold, "ks_statistic": ks_threshold,
                       "absolute_null_rate_change": null_rate_delta_threshold},
        "method": "Reference-only quantile bins; +/-infinity tails; 0.5 count smoothing; natural-log PSI",
        "interpretation": "Screen for input-distribution changes; no inference about concept drift or deployment safety.",
        "features": {},
    }
    ks_names, pvalues = [], []
    for name in columns:
        ref = reference[name].dropna().to_numpy(dtype=float)
        cur = current[name].dropna().to_numpy(dtype=float)
        ref_null = float(reference[name].isna().mean()) if len(reference) else None
        cur_null = float(current[name].isna().mean()) if len(current) else None
        null_delta = abs(cur_null - ref_null) if ref_null is not None and cur_null is not None else None
        entry = {"reference_nonnull": len(ref), "current_nonnull": len(cur),
                 "reference_null_rate": ref_null, "current_null_rate": cur_null,
                 "absolute_null_rate_change": null_delta, "psi": None,
                 "ks_statistic": None, "ks_pvalue": None, "ks_pvalue_holm": None,
                 "bin_edges": None, "alerts": [], "status": "ok"}
        if enough_rows and null_delta >= null_rate_delta_threshold:
            entry["alerts"].append("null_rate_change")
        if not enough_rows:
            entry["status"] = "insufficient_window"
        elif min(len(ref), len(cur)) < min_window:
            entry["status"] = "insufficient_nonnull_values"
        else:
            edges = reference_edges(ref, bins)
            psi = population_stability_index(ref, cur, edges)
            ks = ks_2samp(ref, cur, alternative="two-sided", method="asymp")
            entry.update({"psi": psi, "ks_statistic": float(ks.statistic),
                          "ks_pvalue": float(ks.pvalue),
                          "bin_edges": ["-inf" if x == -np.inf else "+inf" if x == np.inf else float(x) for x in edges]})
            if psi >= psi_threshold:
                entry["alerts"].append("psi_change")
            if ks.statistic >= ks_threshold:
                entry["alerts"].append("ks_effect_size_change")
            ks_names.append(name)
            pvalues.append(float(ks.pvalue))
        result["features"][name] = entry
    for name, adjusted in zip(ks_names, _holm_adjust(pvalues)):
        result["features"][name]["ks_pvalue_holm"] = adjusted
    result["alert_features"] = [name for name, entry in result["features"].items() if entry["alerts"]]
    result["insufficient_features"] = [name for name, entry in result["features"].items() if entry["status"] != "ok"]
    if enough_rows:
        result["status"] = "alert" if result["alert_features"] else "incomplete" if result["insufficient_features"] else "ok"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--current", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--columns", nargs="+")
    parser.add_argument("--min-window", type=int, default=500)
    parser.add_argument("--bins", type=int, default=10)
    args = parser.parse_args()
    try:
        report = compare_windows(pd.read_csv(args.reference), pd.read_csv(args.current),
                                 args.columns, bins=args.bins, min_window=args.min_window)
    except (ValueError, OSError, pd.errors.ParserError) as error:
        parser.error(str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": report["status"], "alert_features": report["alert_features"],
                      "output": str(args.output)}))


if __name__ == "__main__":
    main()
