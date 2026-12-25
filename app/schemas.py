"""Request and response models."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Transaction(BaseModel):
    """One card transaction.

    V1 to V28 are the anonymised PCA features from the ULB dataset. Pass them
    as a 28-element list in order (V1 first).
    """

    model_config = ConfigDict(extra="forbid")

    time_seconds: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Seconds since the first transaction in the dataset window.",
        examples=[40610.0],
    )
    amount: float = Field(
        ge=0,
        allow_inf_nan=False,
        description="Transaction amount in the dataset currency.",
        examples=[129.0],
    )
    v: Annotated[
        list[float],
        Field(
            min_length=28,
            max_length=28,
            description="V1 through V28 PCA features, in order.",
        ),
    ]

    @field_validator("v")
    @classmethod
    def _finite_vector(cls, value: list[float]) -> list[float]:
        if not all(math.isfinite(item) for item in value):
            raise ValueError("every feature in v must be a finite number")
        return value


class ScoreResponse(BaseModel):
    risk_score: float = Field(ge=0, le=1)
    decision: Literal["approve", "review"]
    threshold: float
    model_name: str


class BatchRequest(BaseModel):
    transactions: Annotated[list[Transaction], Field(min_length=1, max_length=500)]


class BatchResponse(BaseModel):
    results: list[ScoreResponse]
    flagged: int
    flag_rate: float
    threshold: float
