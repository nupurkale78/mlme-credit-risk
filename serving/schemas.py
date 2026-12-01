"""Strict, versioned API contracts; no silent string-to-number coercion."""
from math import inf, nextafter
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt, create_model, model_validator

from src.config import CATEGORICAL, FEATURES

# Training considers a cutoff just above the largest observed score to flag
# nobody. When that score is one, this exact finite sentinel preserves >=
# comparison semantics. The cutoff is a decision policy, not a probability.
MAX_DECISION_THRESHOLD = nextafter(1.0, inf)


class FeatureBase(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def check_types_and_missingness(cls, values):
        if isinstance(values, dict):
            if sum(value is None for value in values.values()) > 3:
                raise ValueError("At most three features may be explicitly null")
            for value in values.values():
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                    # Keys are untrusted too: an escaped lone surrogate in an
                    # unknown key can make Pydantic's error construction fail
                    # if interpolated into this message.
                    raise ValueError("Feature values must be JSON numbers or null")
        return values


_fields = {}
for _name in FEATURES:
    if _name in CATEGORICAL:
        _type = Annotated[StrictInt, Field(ge=-2, le=9)]
    elif _name == "LIMIT_BAL":
        _type = Annotated[float, Field(strict=True, gt=0, le=100_000_000)]
    elif _name.startswith("PAY_AMT"):
        _type = Annotated[float, Field(strict=True, ge=0, le=100_000_000)]
    else:
        # Credit balances can be negative. The large finite cap is a transport
        # plausibility bound, not a claim about the model's validated support.
        _type = Annotated[float, Field(strict=True, ge=-100_000_000, le=100_000_000)]
    _fields[_name] = (_type | None, Field(...))

Features = create_model("Features", __base__=FeatureBase, **_fields)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    record_id: Annotated[str, Field(strict=True, min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")]
    features: Features


class PredictResponse(BaseModel):
    record_id: str
    risk_score: Annotated[float, Field(ge=0, le=1)]
    flag_for_review: bool
    threshold: Annotated[float, Field(ge=0, le=MAX_DECISION_THRESHOLD)]
    model_version: str
    warnings: list[str]
