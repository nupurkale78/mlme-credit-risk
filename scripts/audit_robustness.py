"""Measure validation-only sensitivity of the unchanged fitted model.

This post-selection diagnostic neither trains a model nor selects a threshold.
Simulated missingness and marginal permutation are stress probes, not estimates
of deployment performance or causal feature effects.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.inspection import permutation_importance
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ARTIFACT_PATH, FEATURES, ROOT, SEED, TARGET
from src.data_pipeline import load_data, sha256, split_data
from src.evaluate import metrics


def missingness_masks(n_rows):
    """Define masks without inspecting labels or model responses.

    The random one-null mask is a subset of the random three-null mask. Every
    row receives a uniformly sampled feature ordering from the same fixed RNG.
    Targeted probes remove recent repayment status, then the latest monthly
    status/bill/payment triplet to represent a possible upstream feed failure.
    """
    shape = (n_rows, len(FEATURES))
    order = np.argsort(np.random.default_rng(SEED).random(shape), axis=1)
    rows = np.arange(n_rows)[:, None]
    masks = {'complete': np.zeros(shape, dtype=bool)}
    for count in (1, 3):
        mask = np.zeros(shape, dtype=bool)
        mask[rows, order[:, :count]] = True
        masks[f'random_{count}_null_per_row'] = mask
    for name, fields in [
        ('PAY_0_null', ['PAY_0']),
        ('latest_month_triplet_null', ['PAY_0', 'BILL_AMT1', 'PAY_AMT1']),
    ]:
        mask = np.zeros(shape, dtype=bool)
        mask[:, [FEATURES.index(field) for field in fields]] = True
        masks[name] = mask
    return masks


def run_audit():
    artifact_digest = sha256(ARTIFACT_PATH)
    selection_path = ROOT / 'results' / 'training_selection.json'
    selection_digest = sha256(selection_path)
    selection = json.loads(selection_path.read_text())
    metadata = json.loads((ROOT / 'artifacts' / 'metadata.json').read_text())
    if artifact_digest != metadata['artifact_sha256']:
        raise ValueError('Artifact differs from recorded training metadata.')
    bundle = joblib.load(ARTIFACT_PATH)
    if bundle['threshold'] != selection['threshold']:
        raise ValueError('Artifact threshold differs from frozen selection.')
    if bundle['feature_names'] != FEATURES:
        raise ValueError('Artifact feature order differs from the input contract.')

    parts, _ = split_data(load_data(), save=False)
    validation = parts['validation']
    x = validation[FEATURES].astype(float)
    y = validation[TARGET]
    if x.isna().any().any():
        raise ValueError('The clean validation baseline must have no nulls.')
    pipeline, threshold = bundle['pipeline'], bundle['threshold']
    scenarios = {}
    with threadpool_limits(limits=1):
        baseline_scores = pipeline.predict_proba(x)[:, 1]
        baseline_decisions = baseline_scores >= threshold
        for name, mask in missingness_masks(len(x)).items():
            perturbed = x.mask(mask)
            scores = pipeline.predict_proba(perturbed)[:, 1]
            if not np.isfinite(scores).all():
                raise ValueError(f'Nonfinite scores in {name}.')
            displacement = np.abs(scores - baseline_scores)
            flips = (scores >= threshold) != baseline_decisions
            scenarios[name] = {
                'metrics': metrics(y, scores, threshold),
                'missing_cells': int(mask.sum()),
                'nulls_per_row': int(mask.sum(axis=1)[0]),
                'missing_count_by_feature': dict(zip(FEATURES, mask.sum(axis=0).tolist())),
                'mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest(),
                'mean_absolute_score_change': float(displacement.mean()),
                'p95_absolute_score_change': float(np.quantile(displacement, 0.95)),
                'decision_flips': int(flips.sum()),
                'decision_flip_rate': float(flips.mean()),
                'new_review_flags': int(np.sum(flips & ~baseline_decisions)),
                'removed_review_flags': int(np.sum(flips & baseline_decisions)),
            }
        importance = permutation_importance(
            pipeline, x, y, scoring='average_precision', n_repeats=5,
            random_state=SEED, n_jobs=1,
        )

    # Diagnostics cannot silently replace the fit or decision policy.
    if sha256(ARTIFACT_PATH) != artifact_digest or sha256(selection_path) != selection_digest:
        raise RuntimeError('Artifact or frozen selection changed during the audit.')
    return {
        'experiment': 'Post-selection validation-only missingness and permutation sensitivity',
        'dataset_sha256': metadata['dataset_sha256'],
        'artifact_sha256': artifact_digest,
        'selection_sha256': selection_digest,
        'model_version': bundle['model_version'],
        'selected_model': selection['selected_model'],
        'threshold': threshold,
        'partition': 'validation',
        'n': len(x),
        'validation_record_ids_sha256': hashlib.sha256(
            ','.join(str(int(v)) for v in validation['ID']).encode()
        ).hexdigest(),
        'seed': SEED,
        'model_or_threshold_updated': False,
        'test_rows_scored': 0,
        'mask_design': {
            'random': 'Uniform feature ordering per row using NumPy default_rng(42); first 1 or 3 features set to null.',
            'targeted': 'PAY_0 alone; or PAY_0, BILL_AMT1 and PAY_AMT1 together, for every validation record.',
            'contract': 'At most three null features per row, matching the current serving acceptance budget.',
        },
        'scenarios': scenarios,
        'permutation_importance': {
            'metric': 'Decrease in validation average precision after permuting one original feature',
            'repetitions': 5,
            'seed': SEED,
            'features': [
                {'feature': FEATURES[i], 'mean_ap_decrease': float(importance.importances_mean[i]),
                 'sd_ap_decrease': float(importance.importances_std[i]),
                 'ap_decreases': importance.importances[i].tolist()}
                for i in np.argsort(-importance.importances_mean)
            ],
        },
        'limitations': [
            'Validation was already used for selection; these are descriptive diagnostics, not a new unbiased performance estimate.',
            'Simulated random and targeted null patterns do not establish robustness to real deployment missingness.',
            'A count-based null budget does not guarantee predictive quality: the identity of missing fields matters.',
            'Marginal permutation may create unrealistic combinations of correlated monthly features; importance is not causal.',
            'Permutation SD describes variation across five shuffles, not statistical confidence or retraining uncertainty.',
            'No retraining, feature selection, threshold tuning or test scoring occurs in this script.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results' / 'robustness.json')
    args = parser.parse_args()
    result = run_audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for name, scenario in result['scenarios'].items():
        metric = scenario['metrics']
        print(f'{name}: AP={metric["average_precision"]:.6f}, '
              f'recall={metric["recall"]:.4f}, precision={metric["precision"]:.4f}, '
              f'review={metric["flag_rate"]:.4f}, '
              f'flips={scenario["decision_flip_rate"]:.4f}')
    print(args.output)


if __name__ == '__main__':
    main()
