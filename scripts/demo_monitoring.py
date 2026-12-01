"""Reproduce cross-sectional comparison and a deliberately injected drift demo."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import NUMERIC, ROOT, SEED
from src.data_pipeline import load_data, split_data
from src.monitor import compare_windows


def main():
    parts, _ = split_data(load_data(), save=False)
    reference = parts['train'][NUMERIC].copy()
    current = parts['validation'][NUMERIC].copy()
    # Deliberately synthetic: no test rows or outcomes are inspected.
    shifted = reference.sample(n=min(len(current), len(reference)), random_state=SEED).copy()
    shifted['LIMIT_BAL'] *= 3
    missing_count = int(0.1 * len(shifted))
    shifted.loc[shifted.index[:missing_count], 'BILL_AMT1'] = float('nan')
    (ROOT / 'results').mkdir(exist_ok=True)
    reference.to_csv(ROOT / 'data' / 'monitor_reference.csv', index=False)
    current.to_csv(ROOT / 'data' / 'monitor_current.csv', index=False)
    shifted.to_csv(ROOT / 'data' / 'monitor_shifted.csv', index=False)
    comparisons = [
        ('drift_reference.json', current,
         'Training versus validation feature distributions: cross-sectional comparison, not temporal or production drift.'),
        ('drift_shifted.json', shifted,
         'Synthetic training-derived sample; LIMIT_BAL multiplied by 3 and BILL_AMT1 made missing for first 10% of sampled rows. Not observed production drift.'),
    ]
    for filename, window, description in comparisons:
        report = compare_windows(reference, window, columns=NUMERIC)
        report['experiment'] = {
            'description': description, 'reference': 'training split only',
            'seed': SEED, 'numeric_features': NUMERIC,
            'excluded_from_detector': 'Categorical repayment statuses; their category-frequency/unknown-code monitoring is proposed separately.',
        }
        if filename == 'drift_shifted.json':
            report['experiment']['injected_missing_count'] = missing_count
        output = ROOT / 'results' / filename
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps({'output': str(output.relative_to(ROOT)), 'status': report['status'],
                          'reference_rows': len(reference), 'current_rows': len(window),
                          'alerts': {name: report['features'][name]['alerts'] for name in report['alert_features']}}))


if __name__ == '__main__':
    main()
