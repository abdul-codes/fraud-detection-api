from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.main import app
from fraud.scoring import DECISION_APPROVE, DECISION_REVIEW, load_scorer


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def examples(client: TestClient) -> list[dict[str, Any]]:
    response = client.get("/api/examples")
    assert response.status_code == 200
    data: list[dict[str, Any]] = response.json()
    assert len(data) >= 4
    return data


def test_health(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model"] == "hist_gradient_boosting"


def test_model_info_has_evaluation_and_threshold(client: TestClient) -> None:
    info = client.get("/api/model-info").json()
    assert info["selected_model"] == "hist_gradient_boosting"
    assert 0 < info["decision_threshold"] < 1
    assert info["test_metrics"]["ranking"]["pr_auc"] > 0.70
    assert info["test_metrics"]["classification"]["flagged"] > 0
    assert info["test_metrics"]["baselines"]["no_model_cost"] > 0
    assert len(info["limitations"]) >= 3


def test_examples_shape(examples: list[dict[str, Any]]) -> None:
    for example in examples:
        assert len(example["v"]) == 28
        assert example["amount"] >= 0
        assert example["time_seconds"] >= 0
        assert example["actual_label"] in {"fraud", "legit"}


@pytest.mark.parametrize(
    ("tag", "expected_decision"),
    [
        ("Fraud, caught", DECISION_REVIEW),
        ("Fraud, missed", DECISION_APPROVE),
        ("Legitimate, flagged for review", DECISION_REVIEW),
        ("Legitimate, cleared", DECISION_APPROVE),
    ],
)
def test_example_decisions_match_tags(
    client: TestClient,
    examples: list[dict[str, Any]],
    tag: str,
    expected_decision: str,
) -> None:
    matches = [example for example in examples if example["tag"] == tag]
    if not matches:
        pytest.skip(f"Example tag not present in this artifact: {tag}")
    example = matches[0]
    payload = {
        "time_seconds": example["time_seconds"],
        "amount": example["amount"],
        "v": example["v"],
    }
    response = client.post("/api/score", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["decision"] == expected_decision
    assert 0.0 <= data["risk_score"] <= 1.0
    assert data["model_name"] == "hist_gradient_boosting"
    assert 0 < data["threshold"] < 1


def test_score_rejects_bad_input(client: TestClient, examples: list[dict[str, Any]]) -> None:
    example = examples[0]
    payload = {
        "time_seconds": example["time_seconds"],
        "amount": example["amount"],
        "v": example["v"],
    }
    bad_vector = client.post("/api/score", json={**payload, "v": example["v"][:-1]})
    assert bad_vector.status_code == 422
    assert client.post("/api/score", json={**payload, "amount": -1}).status_code == 422
    assert client.post("/api/score", json={**payload, "extra": 1}).status_code == 422
    bad_type = client.post("/api/score", json={**payload, "v": ["not-a-number"] * 28})
    assert bad_type.status_code == 422


def test_batch_scoring(client: TestClient, examples: list[dict[str, Any]]) -> None:
    payload = {
        "transactions": [
            {"time_seconds": item["time_seconds"], "amount": item["amount"], "v": item["v"]}
            for item in examples[:3]
        ]
    }
    response = client.post("/api/score/batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["results"]) == 3
    reviewed = sum(result["decision"] == DECISION_REVIEW for result in data["results"])
    assert data["flagged"] == reviewed
    assert data["flag_rate"] == pytest.approx(data["flagged"] / 3)
    assert data["threshold"] == data["results"][0]["threshold"]


def test_root_serves_demo_page(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Card Fraud" in response.text
    assert "app.js" in response.text


def test_artifact_is_compatible_with_current_features(client: TestClient) -> None:
    artifact_path = Path(__file__).resolve().parents[1] / "artifacts" / "model.joblib"
    scorer = load_scorer(artifact_path)
    scores = scorer.score_many([0.0], [10.0], [[0.0] * 28])
    assert len(scores) == 1
    assert 0.0 <= scores[0] <= 1.0
    assert scorer.decide(1.0) == DECISION_REVIEW
    assert scorer.decide(0.0) == DECISION_APPROVE
