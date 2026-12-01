"""Tests for operationally important drift edge cases."""
import json

import numpy as np
import pandas as pd
import pytest

from src.monitor import compare_windows


def test_identical_windows_are_not_flagged():
    frame = pd.DataFrame({"balance": np.arange(1000, dtype=float)})
    report = compare_windows(frame, frame.copy())
    assert report["status"] == "ok"
    assert report["features"]["balance"]["psi"] == 0
    assert report["features"]["balance"]["ks_statistic"] == 0
    json.dumps(report, allow_nan=False)


def test_shift_uses_unchanged_reference_bins_including_tails():
    ref = pd.DataFrame({"balance": np.arange(1000, dtype=float)})
    same = compare_windows(ref, ref)["features"]["balance"]
    shifted = compare_windows(ref, ref + 10000)["features"]["balance"]
    assert shifted["bin_edges"] == same["bin_edges"]
    assert shifted["bin_edges"][0] == "-inf"
    assert shifted["bin_edges"][-1] == "+inf"
    assert shifted["psi"] >= 0.2
    assert shifted["ks_statistic"] == 1


@pytest.mark.parametrize("shift", [-1.0, 1.0])
def test_constant_reference_detects_shift_in_both_directions(shift):
    ref = pd.DataFrame({"value": np.zeros(500)})
    result = compare_windows(ref, ref + shift)["features"]["value"]
    assert result["psi"] > 0.2
    assert "psi_change" in result["alerts"]


def test_insufficient_window_does_not_claim_no_drift():
    ref = pd.DataFrame({"value": np.zeros(500)})
    report = compare_windows(ref, pd.DataFrame({"value": np.ones(499)}))
    assert report["status"] == "insufficient_window"
    assert report["features"]["value"]["psi"] is None
    assert report["insufficient_features"] == ["value"]


def test_null_rate_change_not_hidden_by_nonnull_drift_comparison():
    ref = pd.DataFrame({"value": np.arange(1000, dtype=float)})
    current = ref.copy()
    current.loc[:599, "value"] = np.nan
    report = compare_windows(ref, current)
    entry = report["features"]["value"]
    assert report["status"] == "alert"
    assert "null_rate_change" in entry["alerts"]
    assert entry["status"] == "insufficient_nonnull_values"
    assert entry["psi"] is None


def test_all_null_windows_are_incomplete_and_valid_json():
    frame = pd.DataFrame({"value": np.full(500, np.nan)})
    report = compare_windows(frame, frame)
    assert report["status"] == "incomplete"
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("current", [pd.DataFrame({"other": [1.0]}),
                                     pd.DataFrame({"value": [np.inf]}),
                                     pd.DataFrame({"value": ["wrong type"]})])
def test_bad_schema_or_infinite_values_rejected(current):
    with pytest.raises(ValueError):
        compare_windows(pd.DataFrame({"value": [1.0]}), current)


def test_holm_adjusted_pvalues_are_no_smaller_than_raw():
    ref = pd.DataFrame({"a": np.arange(1000), "b": np.arange(1000)})
    current = ref + 40
    report = compare_windows(ref, current)
    for entry in report["features"].values():
        assert entry["ks_pvalue"] <= entry["ks_pvalue_holm"] <= 1
