---
title: Card Fraud Scoring API
emoji: 🛡️
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Card fraud risk scoring with a cost-tuned review threshold
---

# Card Fraud Scoring API

Score card transactions for fraud risk, then turn the score into an approve or review decision using a threshold tuned to the economics of a manual review queue.

The model is a balanced `HistGradientBoostingClassifier` trained on the public **ULB Credit Card Fraud** dataset: 284,807 transactions over two days, 492 of them fraud (0.1727%). It is evaluated on a held-out future period, and the repository includes a browser demo, a FastAPI service, tests and a Docker image for Hugging Face Spaces.

**Stack:** Python 3.12, scikit-learn, pandas, FastAPI, vanilla JavaScript, Docker, Hugging Face Spaces

---

## Results

### Data and split

| Period | Rows | Frauds | Fraud rate |
| --- | ---: | ---: | ---: |
| Full dataset | 284,807 | 492 | 0.1727% |
| Train (earliest 60%) | 170,884 | 360 | 0.2107% |
| Validation (next 20%) | 56,961 | 57 | 0.1001% |
| Test (most recent 20%) | 56,962 | 75 | 0.1317% |

The split is chronological. Nothing is shuffled. The model trains on the earliest period, the decision threshold is chosen on validation, and the test period is used once for the final report.

### Model selection on validation

| Candidate | Validation PR-AUC | Validation ROC-AUC |
| --- | ---: | ---: |
| Logistic regression + StandardScaler (balanced) | 0.757 | 0.973 |
| HistGradientBoostingClassifier (balanced, 300 iterations) | **0.794** | 0.981 |

`hist_gradient_boosting` was selected. Its decision threshold was then chosen on validation to minimise expected cost at a review cost of 5.0 units.

### Held-out test results at the chosen threshold

| Metric | Value |
| --- | ---: |
| PR-AUC (average precision) | 0.778 |
| ROC-AUC | 0.972 |
| Precision | 0.900 (54 true alerts out of 60 flagged) |
| Recall | 0.720 (54 of 75 frauds caught) |
| F1 | 0.800 |
| True positives / false positives | 54 / 6 |
| False negatives / true negatives | 21 / 56,881 |
| Flagged for review | 60 of 56,962 payments (0.105%) |
| Decision threshold | 0.934786 |

### Cost at the chosen threshold

`cost = missed fraud amount + review_cost * flagged count`

| Policy | Cost | Notes |
| --- | ---: | --- |
| Review nothing | 7,729.26 | All 75 test frauds become losses |
| Model + review queue | **3,226.79** | 2,926.79 missed fraud + 60 reviews at 5.00 |
| Review everything | 284,810.00 | 56,962 reviews at 5.00 |

The model avoids **4,502.47** (58.25%) of the no-review fraud loss while sending only 0.105% of payments to manual review.

All amounts and review costs are in the dataset's amount units, not real currency. The review cost is an assumption; changing it moves the threshold. Validation-selected thresholds and test costs for a few review costs are in `artifacts/metrics.json`:

| Review cost | Threshold | Test flagged | Test flag rate | Test cost |
| ---: | ---: | ---: | ---: | ---: |
| 1.0 | 0.002667 | 661 | 1.16% | 3,010.89 |
| 2.0 | 0.009870 | 292 | 0.51% | 2,941.89 |
| 5.0 | 0.934786 | 60 | 0.11% | 3,226.79 |
| 10.0 | 0.934786 | 60 | 0.11% | 3,526.79 |
| 20.0 | 0.934786 | 60 | 0.11% | 4,126.79 |

---

## How it works

1. **Features.** The model sees `V1` to `V28` (the dataset's anonymised PCA components), `log1p(Amount)` and the within-day cycle of `Time` as `sin` and `cos` values. Raw `Time` is dropped because it only exists relative to the dataset's first transaction and would not be available in production.
2. **Model.** `HistGradientBoostingClassifier` with balanced class weights, 300 iterations, learning rate 0.05, 31 leaves and L2 regularisation 1.0. It is trained on 170,884 rows and 360 frauds.
3. **Threshold.** For every candidate threshold on validation, the cost is computed as missing fraud amount plus the review cost times the number of flagged payments. The minimum-cost threshold is stored with the model.
4. **Serving.** The FastAPI service loads the joblib artifact (493 KB), validates each transaction with Pydantic, scores it and compares the score with the threshold. The static demo page calls the same `/api/score` endpoint.

The API returns a **risk score**, not a calibrated probability. The score is useful for ranking and for the threshold rule.

## Demo page

The service serves a browser demo at `/`:

- Five real held-out test transactions: a caught fraud, a missed fraud, a legitimate payment sent to review and a legitimate cleared payment.
- Selecting a case posts it to `POST /api/score` and shows the score, the risk meter against the threshold, and what actually happened.
- Evaluation metrics and the cost scenario are loaded from `/api/model-info`.

The page has no external fonts, CDNs or trackers. Its JavaScript is in `app/static/app.js`.

---

## API

Interactive docs are at `/docs`. All endpoints are under `/api`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness and loaded model name |
| `GET` | `/api/model-info` | Evaluation metrics, split details, threshold and limitations |
| `GET` | `/api/examples` | Held-out demo transactions (with ground-truth labels) |
| `POST` | `/api/score` | Score one transaction |
| `POST` | `/api/score/batch` | Score 1 to 500 transactions |

### Score one transaction

Request body fields:

| Field | Type | Rules |
| --- | --- | --- |
| `time_seconds` | number | Finite, at least 0. Seconds since the first transaction in the dataset window |
| `amount` | number | Finite, at least 0. Transaction amount in dataset units |
| `v` | array of 28 numbers | `V1` to `V28` in order. Every value must be finite |

Extra fields are rejected.

The easiest runnable request uses an example from the API:

```bash
python - <<'PY'
import json, urllib.request

base = "http://localhost:8000"
examples = json.load(urllib.request.urlopen(f"{base}/api/examples"))
payload = {key: examples[0][key] for key in ("time_seconds", "amount", "v")}
request = urllib.request.Request(
    f"{base}/api/score",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
print(json.dumps(json.load(urllib.request.urlopen(request)), indent=2))
PY
```

Response:

```json
{
  "risk_score": 0.999993,
  "decision": "review",
  "threshold": 0.9347858201477741,
  "model_name": "hist_gradient_boosting"
}
```

### Batch scoring

Send `{"transactions": [ ... ]}` where each item uses the same fields as `/api/score`. Returns a `results` array plus `flagged`, `flag_rate` and `threshold`. The request is limited to 500 transactions.

---

## Run locally

### Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- About 150 MB of free disk for the dataset (download only needed for retraining)

### Setup and run the API

```bash
git clone https://github.com/abdul-codes/fraud-detection-api.git
cd fraud-detection-api
uv sync
uv run uvicorn app.main:app --reload --port 8000
```

Open <http://localhost:8000> for the demo and <http://localhost:8000/docs> for Swagger UI.

The trained artifact in `artifacts/` is committed, so serving and scoring work without the dataset.

### Retrain from scratch

```bash
uv run python -m fraud.data                       # downloads data/creditcard.csv (~144 MB)
uv run python -m fraud.train --data data/creditcard.csv --artifacts artifacts
```

Options: `--review-cost 5.0`, `--data PATH`, `--artifacts DIR`. Training takes about 20 seconds on CPU. It rewrites `artifacts/model.joblib`, `artifacts/metrics.json` and `artifacts/examples.json`.

### Tests and checks

```bash
uv run pytest -q        # 25 tests: features, splits, metrics, threshold search, API, artifact
uv run ruff check .
uv run mypy             # strict mode
```

The tests do not need the dataset; they use the committed model artifact and small synthetic frames.

## Docker

```bash
docker build -t fraud-detection-api .
docker run --rm -p 7860:7860 fraud-detection-api
```

Open <http://localhost:7860>.

The image uses `python:3.12-slim`, installs only runtime dependencies, and serves on port 7860. It does not need the dataset because `artifacts/model.joblib` is included.

## Deploy to Hugging Face Spaces

This repository is ready for a **Docker Space**:

1. Create a new Hugging Face Space with SDK **Docker** and a blank template.
2. Add the Space repo as a Git remote and push `main`.
3. The README YAML header sets `sdk: docker` and `app_port: 7860`; the Dockerfile binds `0.0.0.0:7860`.
4. No secrets or environment variables are required for inference.

The public `artifacts/model.joblib` was trained on the ULB benchmark. No dataset rows are bundled beyond the five labelled demo examples.

---

## Project structure

```text
app/
  main.py            FastAPI routes, model loading, static mount
  schemas.py         Pydantic request and response models
  static/
    index.html       Demo page markup
    styles.css       Responsive editorial theme
    app.js           Fetch model info, examples, scoring
fraud/
  data.py            Dataset download, validation, chronological split
  features.py        Feature engineering shared by training and serving
  evaluation.py      Ranking metrics, cost, threshold search
  train.py           Candidate training, threshold selection, artifact writing
  scoring.py         Artifact loading, scoring, decision rule
artifacts/
  model.joblib       Trained model package (493 KB)
  metrics.json       Full evaluation report used by the API and demo
  examples.json      Five held-out demo transactions
tests/               25 pytest tests
data/                Dataset directory (CSV is gitignored)
Dockerfile           Hugging Face Spaces / container image
.github/workflows/   CI: Ruff, mypy, pytest
```

## Dataset

- **Name:** Credit Card Fraud Detection
- **Source:** Machine Learning Group, Université Libre de Bruxelles (ULB) and Worldline, shared on Kaggle; CSV mirror used for download: <https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv>
- **Contents:** transactions by European cardholders in September 2013 over two days. 284,807 rows, 31 columns, 492 frauds.
- **Features:** `Time` (seconds since the first transaction), `V1` to `V28` (PCA components), `Amount`, `Class`.
- The CSV is not redistributed in this repository; `python -m fraud.data` downloads it.

## Limitations

- **No reason codes.** The 28 PCA features are anonymised, so the model cannot say "unusual location" or "new device" in human terms. A production model would use interpretable features and SHAP or similar explanations.
- **Small test sample.** The test period has 75 frauds. A one-fraud change moves recall by about 1.3 percentage points. Confidence intervals are wide.
- **No calibration.** Scores rank risk well but are not calibrated probabilities. If probability estimates are needed, fit isotonic or Platt calibration on a separate period.
- **Threshold depends on assumptions.** Review cost 5.0 is illustrative. The sensitivity table shows how the threshold and flag rate move with that assumption.
- **Benchmark only.** The dataset has no merchant, device, IP, velocity or chargeback features. It is useful for showing the full pipeline: time-aware evaluation, model comparison, cost-based threshold, serving and tests. It is not a production fraud system.
- **Not financial or legal advice.** Predictions are model outputs. Decisions about customers and payments need human review and business rules.

## License

MIT for the code. The dataset has its own terms; see the Kaggle page for the ULB/Worldline dataset.
