"""Dataset integrity checks and duplicate-aware, stratified partitioning."""
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from src.config import FEATURES, TARGET, SEED, DATA_PATH, ROOT, EXCLUDED

EXPECTED_SHA256 = '56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_data(path=DATA_PATH):
    if sha256(path) != EXPECTED_SHA256:
        raise ValueError('Dataset checksum mismatch: obtain the original UCI archive.')
    with zipfile.ZipFile(path) as archive:
        with archive.open('default of credit card clients.xls') as stream:
            frame = pd.read_excel(stream, header=1, engine='xlrd')
    if len(frame) != 30000 or not frame['ID'].is_unique:
        raise ValueError('Unexpected dataset size or duplicate record IDs.')
    if set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError('Invalid target labels.')
    if not np.isfinite(frame[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError('Unexpected missing or non-finite source features.')
    return frame


def feature_groups(frame):
    """Group identical final predictor profiles, without inspecting target labels."""
    return frame[FEATURES].apply(
        lambda row: hashlib.sha256(','.join(str(int(v)) for v in row).encode()).hexdigest(),
        axis=1,
    )


def split_data(frame, save=True):
    groups = feature_groups(frame)
    folds = np.full(len(frame), -1, dtype=int)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, heldout) in enumerate(splitter.split(frame[FEATURES], frame[TARGET], groups)):
        folds[heldout] = fold
    split = np.where(folds == 0, 'test', np.where(folds == 1, 'validation', 'train'))
    manifest = pd.DataFrame({'record_id':frame['ID'], 'feature_group':groups,
                             'fold':folds, 'split':split, 'target':frame[TARGET]})
    if manifest.groupby('feature_group')['split'].nunique().max() != 1:
        raise AssertionError('Identical predictor profiles cross partitions.')
    if set(manifest['record_id']) != set(frame['ID']):
        raise AssertionError('Partition manifest is incomplete.')
    if save:
        manifest.to_csv(ROOT / 'data' / 'split_manifest.csv', index=False)
    return {part:frame.loc[split == part].copy() for part in ['train','validation','test']}, manifest


def data_audit(frame, parts, manifest):
    counts = manifest.groupby('feature_group').size()
    conflicting = manifest.groupby('feature_group')['target'].nunique()
    duplicate_groups = counts[counts > 1]
    return {
        'dataset_sha256':sha256(DATA_PATH), 'rows':len(frame), 'features':FEATURES,
        'excluded_columns':EXCLUDED, 'source_missing_values':int(frame.isna().sum().sum()),
        'unique_ids':int(frame['ID'].nunique()), 'unique_feature_groups':int(len(counts)),
        'duplicate_profile_groups':int(len(duplicate_groups)),
        'rows_in_duplicate_profile_groups':int(duplicate_groups.sum()),
        'duplicate_rows_beyond_first':int((counts - 1).sum()),
        'conflicting_label_groups':int((conflicting > 1).sum()),
        'cross_partition_feature_group_overlap':0,
        'feature_group_definition':'SHA256 of the final 19 predictors in fixed column order; excludes target and ID',
        'split_method':'StratifiedGroupKFold(5, shuffle=True, random_state=42); folds2/3/4 train, fold1 validation, fold0 test',
        'splits':{part:{'rows':len(d), 'positives':int(d[TARGET].sum()),
                        'prevalence':float(d[TARGET].mean())} for part,d in parts.items()},
        'pay_categories':{col:sorted(frame[col].unique().tolist()) for col in FEATURES if col.startswith('PAY_') and not col.startswith('PAY_AMT')},
    }


if __name__ == '__main__':
    frame=load_data(); parts,manifest=split_data(frame)
    print(json.dumps(data_audit(frame,parts,manifest),indent=2))
