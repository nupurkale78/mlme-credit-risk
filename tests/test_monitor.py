"""Tests for operationally important drift edge cases."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from src.monitor import compare_windows, main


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


def test_zero_heavy_reference_keeps_zero_and_positive_values_separate():
    reference = pd.DataFrame({"payment": [0.0] * 999 + [1.0]})
    current = pd.DataFrame({"payment": [0.0] * 901 + [1.0] * 99})
    entry = compare_windows(reference, current)["features"]["payment"]
    assert entry["ks_statistic"] < 0.1  # PSI must catch this change independently.
    assert entry["psi"] > 0.2
    assert "psi_change" in entry["alerts"]
    assert 0.0 in entry["bin_edges"]
    assert np.nextafter(0.0, np.inf) in entry["bin_edges"]


@pytest.mark.parametrize("direction", [-np.inf, np.inf])
def test_constant_bin_detects_even_adjacent_representable_values(direction):
    reference = pd.DataFrame({"value": np.ones(500)})
    current = pd.DataFrame({"value": np.full(500, np.nextafter(1.0, direction))})
    entry = compare_windows(reference, current)["features"]["value"]
    assert "psi_change" in entry["alerts"]


@pytest.mark.parametrize("current_missing, expected", [(150, True), (50, True), (149, False)])
def test_null_rate_threshold_handles_exact_and_below_boundary(current_missing, expected):
    reference = pd.DataFrame({"value": [np.nan] * 100 + [1.0] * 900})
    current = pd.DataFrame({"value": [np.nan] * current_missing + [1.0] * (1000 - current_missing)})
    entry = compare_windows(reference, current)["features"]["value"]
    assert ("null_rate_change" in entry["alerts"]) == expected


@pytest.mark.parametrize("current_zeros, expected", [(400, True), (600, True), (401, False)])
def test_ks_threshold_handles_exact_and_below_boundary(current_zeros, expected):
    reference = pd.DataFrame({"value": [0.0] * 500 + [1.0] * 500})
    current = pd.DataFrame({"value": [0.0] * current_zeros + [1.0] * (1000 - current_zeros)})
    entry = compare_windows(reference, current)["features"]["value"]
    assert entry["psi"] < 0.2
    assert ("ks_effect_size_change" in entry["alerts"]) == expected


@pytest.mark.parametrize("value", [1 + 3j, True])
@pytest.mark.parametrize("bad_window", ["reference", "current"])
def test_non_real_numeric_types_are_rejected(value, bad_window):
    windows = {"reference": pd.DataFrame({"value": np.ones(500)}),
               "current": pd.DataFrame({"value": np.ones(500)})}
    windows[bad_window] = pd.DataFrame({"value": [value] * 500})
    with pytest.raises(ValueError, match="real numeric"):
        compare_windows(**windows, columns=["value"])


@pytest.mark.parametrize("setting", ["bins", "min_window"])
@pytest.mark.parametrize("value", [np.nan, np.inf, 2.5, True, "500"])
def test_sample_settings_require_integers(setting, value):
    frame = pd.DataFrame({"value": np.ones(500)})
    with pytest.raises(ValueError, match="integer"):
        compare_windows(frame, frame, **{setting: value})


@pytest.mark.parametrize("setting", ["psi_threshold", "ks_threshold", "null_rate_delta_threshold"])
@pytest.mark.parametrize("value", [np.nan, np.inf, True])
def test_thresholds_require_finite_real_numbers(setting, value):
    frame = pd.DataFrame({"value": np.ones(500)})
    with pytest.raises(ValueError, match="finite positive"):
        compare_windows(frame, frame, **{setting: value})


def test_positive_tiny_thresholds_do_not_flag_identical_windows():
    frame = pd.DataFrame({"value": np.ones(500)})
    report = compare_windows(frame, frame, psi_threshold=1e-15,
                             ks_threshold=1e-15, null_rate_delta_threshold=1e-15)
    assert report["status"] == "ok"


def test_finite_values_that_overflow_quantiles_are_rejected():
    reference = pd.DataFrame({"value": [-np.finfo(float).max] * 500 + [np.finfo(float).max] * 500})
    with pytest.raises(ValueError, match="quantiles overflowed"):
        compare_windows(reference, reference)


def test_equal_distributions_with_unequal_sample_sizes_do_not_alert():
    reference = pd.DataFrame({"value": [0.0] * 450 + [1.0] * 50})
    current = pd.concat([reference] * 100, ignore_index=True)
    report = compare_windows(reference, current)
    assert report["status"] == "ok"
    assert report["features"]["value"]["ks_statistic"] == 0
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("header", ["value,value", "value,"])
def test_cli_rejects_ambiguous_csv_headers(tmp_path, monkeypatch, header):
    source = tmp_path / "features.csv"
    source.write_text(header + "\n" + "0,1\n" * 500)
    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["monitor", "--reference", str(source),
                                     "--current", str(source), "--output", str(output)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert not output.exists()


@pytest.mark.parametrize("overwrite", ["reference", "current"])
def test_cli_refuses_to_overwrite_either_input(tmp_path, monkeypatch, overwrite):
    paths = {name: tmp_path / f"{name}.csv" for name in ["reference", "current"]}
    contents = "value\n" + "1\n" * 500
    for path in paths.values():
        path.write_text(contents)
    monkeypatch.setattr(sys, "argv", ["monitor", "--reference", str(paths["reference"]),
                                     "--current", str(paths["current"]),
                                     "--output", str(paths[overwrite])])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert all(path.read_text() == contents for path in paths.values())
