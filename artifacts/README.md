# Model artifacts

`python -m src.train` creates `model.joblib` and `metadata.json` together. The joblib bundle contains the fitted preprocessing/model pipeline, ordered feature contract, validation-selected threshold, training reference statistics, and model version. Metadata records dataset/artifact SHA-256, versions, training parameters and decision policy.

Only load this project's trusted local artifact. Joblib uses executable serialization; never load user-supplied files. Retrain under the pinned environment rather than loading an artifact across scikit-learn versions. A real deployment would sign immutable artifact releases, verify them at startup, and atomically switch a validated release pointer; those controls are proposed, not implemented.
