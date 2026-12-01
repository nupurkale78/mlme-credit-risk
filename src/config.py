"""Shared feature and reproducibility contract for training and serving."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
TARGET = 'default payment next month'
CATEGORICAL = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
NUMERIC = ['LIMIT_BAL'] + [f'BILL_AMT{i}' for i in range(1, 7)] + [f'PAY_AMT{i}' for i in range(1, 7)]
FEATURES = ['LIMIT_BAL'] + CATEGORICAL + [f'BILL_AMT{i}' for i in range(1, 7)] + [f'PAY_AMT{i}' for i in range(1, 7)]
EXCLUDED = ['ID', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE']
MODEL_VERSION = 'credit-risk-v1'
DATA_PATH = ROOT / 'data' / 'uci_credit_default.zip'
ARTIFACT_PATH = ROOT / 'artifacts' / 'model.joblib'
