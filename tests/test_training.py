"""Leakage and decision-policy tests that exercise independent invariants."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import ROOT, FEATURES, NUMERIC, CATEGORICAL, TARGET
from src.data_pipeline import load_data, split_data, feature_groups
from src.evaluate import choose_threshold


def test_identical_profiles_with_conflicting_labels_stay_together():
    # Ten distinct profiles each occur with both labels: dropping conflicting
    # rows or including the target in the grouping key would violate this test.
    rows = []
    for profile in range(10):
        for target in [0, 1]:
            rows.append({'ID': len(rows)+1,
                         **{feature: profile for feature in FEATURES}, TARGET: target})
    frame = pd.DataFrame(rows)
    parts, manifest = split_data(frame, save=False)
    assert len(manifest) == len(frame) == sum(len(part) for part in parts.values())
    assert manifest['record_id'].is_unique
    assert manifest.groupby('feature_group')['target'].nunique().eq(2).all()
    assert manifest.groupby('feature_group')['split'].nunique().eq(1).all()
    groups = [set(feature_groups(parts[name])) for name in ['train','validation','test']]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]
    for part in parts.values():
        assert set(part[TARGET]) == {0, 1}


@pytest.mark.parametrize('ratio', [1, 5, 10])
@pytest.mark.parametrize('labels,scores', [
    ([0, 1, 0, 1, 1], [.1, .1, .5, .5, .9]),
    ([0, 1, 0, 1], [.5, .5, .5, .5]),
    ([0, 0, 0], [0., .5, 1.]),
    ([1, 1, 1], [0., .5, 1.]),
])
def test_threshold_matches_independent_brute_force(labels, scores, ratio):
    y, s = np.asarray(labels), np.asarray(scores)
    candidates = [np.nextafter(max(s), np.inf), *np.unique(s)]

    def cost(threshold):
        flagged = s >= threshold
        return np.sum(flagged & (y == 0)) + ratio * np.sum(~flagged & (y == 1))

    expected = min(candidates, key=lambda threshold: (cost(threshold), -threshold))
    assert choose_threshold(y, s, ratio) == expected


def test_shipped_artifact_statistics_match_training_rows_only():
    frame = load_data()
    manifest = pd.read_csv(ROOT/'data'/'split_manifest.csv')
    train_ids = set(manifest.loc[manifest['split']=='train', 'record_id'])
    train = frame.loc[frame['ID'].isin(train_ids)]
    bundle = joblib.load(ROOT/'artifacts'/'model.joblib')
    prep = bundle['pipeline'].named_steps['preprocess']
    numeric = prep.named_transformers_['numeric'].named_steps['imputer'].statistics_
    categorical = prep.named_transformers_['categorical']
    np.testing.assert_allclose(numeric, train[NUMERIC].median().to_numpy())
    np.testing.assert_allclose(categorical.named_steps['imputer'].statistics_,
                               train[CATEGORICAL].mode().iloc[0].to_numpy())
    for name, actual in zip(CATEGORICAL, categorical.named_steps['encoder'].categories_):
        np.testing.assert_array_equal(actual, np.sort(train[name].unique()))
    assert bundle['feature_names'] == FEATURES
    assert not set(['ID',TARGET,'SEX','EDUCATION','MARRIAGE','AGE']) & set(FEATURES)
    assert all(item['n'] == len(train) for item in bundle['reference'].values())


def test_frozen_fit_configuration_is_self_consistent():
    frozen = json.loads((ROOT/'results'/'training_selection.json').read_text())
    config = frozen['fit_configuration']
    canonical = json.dumps(config, sort_keys=True, separators=(',', ':'))
    assert hashlib.sha256(canonical.encode()).hexdigest() == frozen['fit_configuration_sha256']
    manifest = pd.read_csv(ROOT/'data'/'split_manifest.csv')
    ids = manifest.loc[manifest['split']=='train','record_id']
    expected = hashlib.sha256(','.join(str(int(v)) for v in ids).encode()).hexdigest()
    assert config['training_record_ids_sha256'] == expected
    bundle = joblib.load(ROOT/'artifacts'/'model.joblib')
    assert bundle['pipeline'].named_steps['model'].get_params() == config['model_parameters'][frozen['selected_model']]
    assert frozen['test_used_for_selection'] is False


def test_artifact_reference_preserves_zero_payment_mass():
    from src.train import reference_statistics

    frame = pd.DataFrame({name: np.zeros(1000) for name in FEATURES})
    frame.loc[999, 'PAY_AMT1'] = 10
    reference = reference_statistics(frame)['PAY_AMT1']
    assert reference['counts'] == [0, 999, 1]
    assert sum(reference['counts']) == reference['n'] == len(frame)
    assert reference['bin_edges'][0] is None and reference['bin_edges'][-1] is None
