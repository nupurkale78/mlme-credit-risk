"""Artifact loading and scoring without a training-process dependency."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import FEATURES
from serving.schemas import PredictRequest, PredictResponse


class Predictor:
    def __init__(self, artifact_path: str | Path):
        # joblib is executable serialization. Load only the trusted locally
        # trained artifact; never accept a path or bytes from an HTTP payload.
        bundle = joblib.load(artifact_path)
        required = {"pipeline", "feature_names", "threshold", "model_version"}
        if not isinstance(bundle, dict) or not required.issubset(bundle):
            raise ValueError("Incompatible artifact contract")
        if list(bundle["feature_names"]) != list(FEATURES):
            raise ValueError("Artifact feature schema does not match the API")
        threshold = float(bundle["threshold"])
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Artifact threshold must be in [0, 1]")
        if not isinstance(bundle["model_version"], str) or not bundle["model_version"]:
            raise ValueError("Artifact version must be a nonempty string")
        self.pipeline = bundle["pipeline"]
        if list(self.pipeline.classes_) != [0, 1]:
            raise ValueError("Expected binary classes [0, 1]")
        self.threshold = threshold
        self.model_version = bundle["model_version"]
        self.training_ranges = bundle.get("training_ranges", {})

    def predict(self, request: PredictRequest) -> PredictResponse:
        return self.predict_many([request])[0]

    def predict_many(self, requests: list[PredictRequest]) -> list[PredictResponse]:
        if not requests:
            raise ValueError("At least one record is required")
        rows = [request.features.model_dump() for request in requests]
        frame = pd.DataFrame([{name: np.nan if values[name] is None else values[name] for name in FEATURES} for values in rows], columns=FEATURES)
        proba = np.asarray(self.pipeline.predict_proba(frame))
        if proba.shape != (len(requests), 2) or not np.isfinite(proba).all() or not np.all((proba >= 0) & (proba <= 1)):
            raise ValueError("Model returned invalid scores")
        if not np.allclose(proba.sum(axis=1), 1.0):
            raise ValueError("Model scores do not sum to one")
        return [self._response(request, float(score)) for request, score in zip(requests, proba[:, 1])]

    def _response(self, request: PredictRequest, score: float) -> PredictResponse:
        values = request.features.model_dump()
        warnings = ["Score is uncalibrated; use only for review prioritization."]
        nulls = [name for name, value in values.items() if value is None]
        if nulls:
            warnings.append("Training-fitted imputation applied: " + ", ".join(nulls))
        outside = []
        for name, limits in self.training_ranges.items():
            value = values.get(name)
            if value is not None and not limits["min"] <= value <= limits["max"]:
                outside.append(name)
        if outside:
            warnings.append("Outside observed training range; review before acting: " + ", ".join(outside))
        return PredictResponse(record_id=request.record_id, risk_score=score,
                               flag_for_review=score >= self.threshold,
                               threshold=self.threshold, model_version=self.model_version,
                               warnings=warnings)
