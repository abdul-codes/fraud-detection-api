"""FastAPI application: scoring endpoints and the static demo page."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from app.schemas import BatchRequest, BatchResponse, ScoreResponse, Transaction
from fraud import __version__
from fraud.scoring import Decision, FraudScorer, load_scorer

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _artifacts_dir() -> Path:
    return Path(os.environ.get("FRAUD_ARTIFACTS_DIR", str(BASE_DIR / "artifacts")))


@lru_cache(maxsize=1)
def get_scorer() -> FraudScorer:
    path = _artifacts_dir() / "model.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at {path}")
    return load_scorer(path)


def _read_json(name: str) -> Any:
    path = _artifacts_dir() / name
    if not path.exists():
        raise HTTPException(status_code=503, detail=f"{name} is not available")
    return json.loads(path.read_text(encoding="utf-8"))


def _response_for(scorer: FraudScorer, score: float, decision: Decision) -> ScoreResponse:
    return ScoreResponse(
        risk_score=round(score, 6),
        decision=decision,
        threshold=scorer.threshold,
        model_name=scorer.model_name,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Load the model before accepting traffic so the first request is fast."""
    get_scorer()
    yield


app = FastAPI(
    title="Card Fraud Scoring API",
    version=__version__,
    description=(
        "Scores card-not-present transactions with a model trained on the public ULB "
        "credit-card fraud dataset. Scores are uncalibrated model outputs, not legal or "
        "financial advice."
    ),
    lifespan=lifespan,
)


@app.get("/api/health", tags=["system"])
def health() -> dict[str, str]:
    scorer = get_scorer()
    return {"status": "ok", "model": scorer.model_name, "version": __version__}


@app.get("/api/model-info", tags=["model"])
def model_info() -> Any:
    return _read_json("metrics.json")


@app.get("/api/examples", tags=["model"])
def examples() -> Any:
    return _read_json("examples.json")


@app.post("/api/score", response_model=ScoreResponse, tags=["scoring"])
def score(transaction: Transaction) -> ScoreResponse:
    scorer = get_scorer()
    score_value = scorer.score_many(
        [transaction.time_seconds], [transaction.amount], [transaction.v]
    )[0]
    return _response_for(scorer, score_value, scorer.decide(score_value))


@app.post("/api/score/batch", response_model=BatchResponse, tags=["scoring"])
def score_batch(payload: BatchRequest) -> BatchResponse:
    scorer = get_scorer()
    scores = scorer.score_many(
        [item.time_seconds for item in payload.transactions],
        [item.amount for item in payload.transactions],
        [item.v for item in payload.transactions],
    )
    results = [
        _response_for(scorer, score_value, scorer.decide(score_value))
        for score_value in scores
    ]
    flagged = sum(result.decision == "review" for result in results)
    return BatchResponse(
        results=results,
        flagged=flagged,
        flag_rate=round(flagged / len(results), 6),
        threshold=scorer.threshold,
    )


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
