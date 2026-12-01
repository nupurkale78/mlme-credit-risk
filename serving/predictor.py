"""Artifact loading and scoring without a training-process dependency."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import CATEGORICAL, FEATURES
from serving.schemas import MAX_DECISION_THRESHOLD, PredictRequest, PredictResponse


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
        if not np.isfinite(threshold) or not 0 <= threshold <= MAX_DECISION_THRESHOLD:
            raise ValueError("Artifact threshold must be in [0, 1] or the next float above 1")
        if not isinstance(bundle["model_version"], str) or not bundle["model_version"]:
            raise ValueError("Artifact version must be a nonempty string")
        self.pipeline = bundle["pipeline"]
        if list(self.pipeline.classes_) != [0, 1]:
            raise ValueError("Expected binary classes [0, 1]")
        self.threshold = threshold
        self.model_version = bundle["model_version"]
        self.training_ranges = bundle.get("training_ranges", {})
        # Exact support matters: e.g. PAY_5=1 lies inside the min/max range
        # but is absent from training and receives an all-zero one-hot block.
        self.training_categories = {
            name: set(reference["categories"])
            for name, reference in bundle.get("reference", {}).items()
            if name in CATEGORICAL and reference.get("kind") == "categorical"
        }
        # Readiness requires the entire inference contract to work, not just
        # successful deserialization. This synthetic canary needs no data file
        # and its score is discarded; it is not a real customer decision.
        canary = PredictRequest.model_validate({
            "record_id": "startup-canary",
            "features": {name: 100000 if name == "LIMIT_BAL" else 0 for name in FEATURES},
        })
        self.predict(canary)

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
        if values["PAY_0"] is None:
            warnings.append("Latest repayment status (PAY_0) is missing; prediction quality may be reduced. Obtain the missing value or arrange manual review.")
        outside = []
        for name, limits in self.training_ranges.items():
            value = values.get(name)
            if value is not None and not limits["min"] <= value <= limits["max"]:
                outside.append(name)
        if outside:
            warnings.append("Outside observed training range; review before acting: " + ", ".join(outside))
        unseen = [name for name, categories in self.training_categories.items()
                  if values[name] is not None and values[name] not in categories]
        if unseen:
            warnings.append("Categorical values absent from training support; encoded as all-zero indicators, review before acting: " + ", ".join(unseen))
        return PredictResponse(record_id=request.record_id, risk_score=score,
                               flag_for_review=score >= self.threshold,
                               threshold=self.threshold, model_version=self.model_version,
                               warnings=warnings)
