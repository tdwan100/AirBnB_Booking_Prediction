# Predict First Airbnb Booking Country

End-to-end Python system for estimating whether a new Airbnb user will book
and, conditional on booking, predicting the most likely named country.

`NDF` means no booking and `other` does not identify a country. Neither is a
country-model label or API result. The repository includes reproducible EDA,
leakage-safe features, chronological model iteration, a committed inference
bundle, batch inference, a FastAPI backend, and a responsive local interface.

## Results

### Stage 1: booking propensity

The binary model treats every target except `NDF` as a completed booking.

| June all-user holdout | ROC-AUC | Average precision | Accuracy | Log loss | Brier |
|---|---:|---:|---:|---:|---:|
| Booking-rate baseline | 0.500000 | 0.376731 | 0.623269 | 0.666272 | 0.236651 |
| **Booking CatBoost** | **0.833373** | **0.747824** | **0.770037** | **0.487742** | **0.159317** |

### Stage 2: country conditional on booking

The country task contains ten labels: AU, CA, DE, ES, FR, GB, IT, NL, PT, and
US. It excludes `NDF` and `other`.

| June specific-country holdout | NDCG@5 | Accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Country-frequency baseline | **0.875611** | **0.800038** | 0.088891 | 0.891508 |
| Original account + session CatBoost | 0.875528 | **0.800038** | 0.088891 | **0.884174** |
| **Hierarchical US/non-US CatBoost** | 0.869368 | 0.783758 | **0.101335** | 1.280861 |

The first model iteration chose US for every user. A second, May-only
experiment suite tested country affinities, candidate ranking, ordered session
text, a journey GRU, and a US/non-US hierarchy. The hierarchy was the only
candidate to improve May macro-F1 by at least 0.01 while keeping NDCG within
0.01 and accuracy within 0.05 of frequency.

On the untouched June holdout it predicts 5,023 US, 195 FR, and 3 IT rows. It
recovers 11.1% of French destinations and improves macro-F1 by 0.01244, at the
cost of 0.00624 NDCG, 0.01628 accuracy, and worse log loss. This is a measured
diversity/recall tradeoff, not evidence that the minority-country problem is
solved.

See the [one-page report](REPORT.md) and
[technical appendix](reports/APPENDIX.md).

## Run locally

Python 3.11–3.13 is supported. The committed artifact starts without
retraining.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m airbnb_country.api
```

Open <http://127.0.0.1:8000>. API documentation is at
<http://127.0.0.1:8000/docs>.

```powershell
$body = @{ user_id = "g3z67e37mb" } | ConvertTo-Json
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/api/predict `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

Example response:

```json
{
  "user_id": "g3z67e37mb",
  "booking_probability": 0.4188,
  "predicted_country": "FR",
  "country_ranking": [
    {"country": "FR", "probability": 0.2601},
    {"country": "US", "probability": 0.2367},
    {"country": "IT", "probability": 0.1153},
    {"country": "ES", "probability": 0.0980},
    {"country": "GB", "probability": 0.0934}
  ],
  "model_version": "0032b59c0b19"
}
```

Country probabilities are conditional on booking and sum to one independently
of `booking_probability`. Unknown IDs return HTTP 404; invalid requests return
HTTP 422. Inference is intentionally limited to the 213,451 IDs in the
generated, target-free feature lookup.

## Data analysis and leakage controls

Place the supplied files at `data/train_users.csv` and `data/sessions.csv`.
Raw CSVs remain ignored by Git.

- 213,451 unique users, 12 raw outcomes, and 10,567,737 session events.
- `NDF` represents 58.35% of users; US is 79.14% of named-country bookings.
- Age is 41.22% missing and includes birth years and invalid values.
- Only 73,815 users (34.58%) have session history.
- Target balance and feature distributions drift over account-creation time.
- `date_first_booking` is excluded because missingness perfectly reveals `NDF`.
- IDs are lookup and join keys only.

Generate target, missingness, temporal-drift, and session-coverage evidence:

```powershell
python -m airbnb_country.eda `
  --users data/train_users.csv `
  --sessions data/sessions.csv `
  --output reports/eda
```

## Preprocessing and feature engineering

Account processing converts birth-year-style ages, invalidates ages outside
18–100, adds missingness and source-quality flags, normalizes categories, and
derives account/first-activity calendar and lag features.

Session processing uses DuckDB for bounded aggregation: event and distinct
counts; duration missingness, sum, mean, median, standard deviation, max, and
p95; top-25 action/detail counts; action-type/device distributions; “other”
buckets; and missing-session indicators. Vocabularies are learned only on each
fit scope.

Creative country features preserve row order to reconstruct each user's last
500 action/detail/type tokens. Train-scoped TF-IDF unigrams/bigrams feed 32
SVD journey components and 24 K-means journey clusters. Bayesian-smoothed
language, hour, month, affiliate, device, and cluster affinities estimate
candidate-country lift without reading future labels.

## Validation and model iteration

Chronological validation represents scoring later users better than a random
split:

| Partition | Booking users | Named-country users |
|---|---:|---:|
| Through April 2014 | 182,810 | 68,552 |
| May 2014 tuning | 14,895 | 5,041 |
| June 2014 holdout | 15,746 | 5,221 |

Initial candidates include destination frequency, one-hot SGD logistic,
account-only CatBoost, four unweighted CatBoost settings, and two balanced
settings. The second iteration adds:

- LightGBM LambdaRank over ten candidate-country rows per user.
- Smoothed country-affinity and language compatibility features.
- Hierarchical CatBoost: US gate plus a nine-country non-US expert.
- CatBoost over ordered session text.
- A compact PyTorch GRU over the last 120 session tokens.

May selects the hierarchy on macro-F1 subject to the fixed NDCG and accuracy
guardrails above. June is evaluated only after selection; the accepted
configuration is then refit on all labeled rows for serving.

Reproduce the creative selection, one-time holdout evaluation, and promotion:

```powershell
python -m airbnb_country.country_experiments `
  --users data/train_users.csv `
  --sessions data/sessions.csv `
  --output artifacts/creative

python -m airbnb_country.country_experiments `
  --users data/train_users.csv `
  --sessions data/sessions.csv `
  --output artifacts/creative `
  --selected-holdout

python -m airbnb_country.country_experiments `
  --users data/train_users.csv `
  --sessions data/sessions.csv `
  --output artifacts/creative `
  --promote-artifact artifacts/final
```

The baseline training workflow remains available through
`python -m airbnb_country.train --help`. Input hashes, configurations, metrics,
feature schemas, model versions, and final models are recorded in
`artifacts/final`.

## Batch inference and verification

```powershell
python -m airbnb_country.predict `
  --model artifacts/final `
  --user-id g3z67e37mb `
  --output predictions.csv

python -m pytest -q --cov=airbnb_country
python -m ruff check .
node --check src/airbnb_country/static/app.js
```

The suite contains 47 tests, enforces at least 80% coverage, and checks schema,
leakage controls, split boundaries, fit-scoped vocabularies/affinities,
serialization, hierarchical probabilities, CLI/API parity, and API errors.

## Limitations and next steps

Session events have no timestamps, so the pipeline cannot prove that every
event occurred before a booking. The hierarchy improves French recall but
does not identify most minority countries and is less calibrated. Next work
should prioritize timestamped pre-booking behavior, explicit searched-listing
geography, calibrated mixture probabilities, class-aware ranking objectives,
future-cohort evaluation, drift monitoring, and a sensitive-feature review.
