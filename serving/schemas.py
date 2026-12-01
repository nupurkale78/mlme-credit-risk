"""Strict, versioned API contracts; no silent string-to-number coercion."""
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt, create_model, model_validator

from src.config import CATEGORICAL, FEATURES


class FeatureBase(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @model_validator(mode="before")
    @classmethod
    def check_types_and_missingness(cls, values):
        if isinstance(values, dict):
            if sum(value is None for value in values.values()) > 3:
                raise ValueError("At most three features may be explicitly null")
            for name, value in values.items():
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                    raise ValueError(f"{name} must be a JSON number or null")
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
    threshold: Annotated[float, Field(ge=0, le=1)]
    model_version: str
    warnings: list[str]
