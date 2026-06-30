# Predict First Airbnb Booking Country

End-to-end Python system for estimating whether a new Airbnb user will book and,
conditional on booking, predicting the most likely specific country.

The distinction matters: `NDF` means no booking and `other` does not identify a
country. Neither is accepted as a country-model label or API result. The
repository includes reproducible EDA, leakage-safe features, measured model
iteration, chronological evaluation, two saved models, batch inference, a
FastAPI backend, and a responsive local interface.

## Results

### Stage 1: booking propensity

The binary model treats every target except `NDF` as a completed booking.

| June all-user holdout | ROC-AUC | Average precision | Accuracy | Log loss | Brier |
|---|---:|---:|---:|---:|---:|
| Booking-rate baseline | 0.500000 | 0.376731 | 0.623269 | 0.666272 | 0.236651 |
| **Booking CatBoost** | **0.833373** | **0.747824** | **0.770037** | **0.487742** | **0.159317** |

### Stage 2: country conditional on booking

The country model is trained and evaluated only on the ten specific labels:
AU, CA, DE, ES, FR, GB, IT, NL, PT, and US. `NDF` and `other` are excluded.

| June specific-country holdout | NDCG@5 | Top-1 accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Country-frequency baseline | **0.875611** | **0.800038** | **0.088891** | 0.891508 |
| Account-only CatBoost | 0.875539 | **0.800038** | **0.088891** | 0.888480 |
| Selected account + sessions | 0.875528 | **0.800038** | **0.088891** | **0.884174** |

This is an intentionally honest negative result. CatBoost improves probability
quality slightly but does not improve ranking or top-1 behavior over country
frequency. All top-1 predictions are `US`, which is 80.0% of the June
specific-country cohort. The ranked top five contains alternatives, but the
available attributes do not separate individual non-US destinations well.

See the [one-page report](REPORT.md) and
[technical appendix](reports/APPENDIX.md).

## Run locally

Python 3.11–3.13 is supported. The compact two-model artifact is committed, so
the application starts without retraining.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m airbnb_country.api
```

Open <http://127.0.0.1:8000>. API documentation is at
<http://127.0.0.1:8000/docs>.

```powershell
$body = @{ user_id = "gxn3p5htnn" } | ConvertTo-Json
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/api/predict `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

Response:

```json
{
  "user_id": "gxn3p5htnn",
  "booking_probability": 0.3682,
  "predicted_country": "US",
  "country_ranking": [
    {"country": "US", "probability": 0.7636},
    {"country": "FR", "probability": 0.0727},
    {"country": "IT", "probability": 0.0381},
    {"country": "ES", "probability": 0.0332},
    {"country": "GB", "probability": 0.0314}
  ],
  "model_version": "742b48e4dff7"
}
```

Country probabilities are conditional on booking and sum to one independently
of `booking_probability`. Unknown IDs return HTTP 404; invalid requests return
HTTP 422.

## Data analysis and leakage controls

Place the supplied files at `data/train_users.csv` and `data/sessions.csv`.
Raw CSVs remain ignored by Git.

- 213,451 labeled users and 12 raw outcomes.
- 10,567,737 session events; 73,815 labeled users have session history.
- `NDF` represents 58.35% of users; `US` dominates known-country bookings.
- Age is 41.22% missing and contains birth years and invalid values.
- `date_first_booking` is excluded because missingness perfectly reveals `NDF`.
- IDs are lookup and join keys only.

The EDA command generates target, missingness, temporal-drift, and session
coverage evidence:

```powershell
python -m airbnb_country.eda `
  --users data/train_users.csv `
  --sessions data/sessions.csv `
  --output reports/eda
```

## Feature engineering

Account features include cleaned age, age-quality flags, normalized signup,
affiliate, language, device, browser, and gender values, calendar components,
and first-activity lag.

Session features include event and distinct-category counts; duration
missingness, sum, mean, median, standard deviation, maximum, and p95; top-25
action/detail counts; action-type/device distributions; “other” buckets; and a
session-presence flag. Vocabularies are learned only from the relevant temporal
fit partition.

## Validation and model iteration

Both stages preserve account-creation order:

| Partition | All users: booking model | Specific countries: country model |
|---|---:|---:|
| Through April 2014 | 182,810 | 68,552 |
| May tuning | 14,895 | 5,041 |
| June holdout | 15,746 | 5,221 |

Country candidates include frequency, one-hot SGD logistic, account-only
CatBoost, four unweighted CatBoost configurations, and two balanced
configurations. May NDCG@5 selects the model, with log loss as tie-breaker.
June is evaluated once. The booking model is compared with a constant-rate
baseline using ROC-AUC, average precision, calibration losses, and accuracy.

Reproduce the reviewed run:

```powershell
python -m airbnb_country.train `
  --users data/train_users.csv `
  --sessions data/sessions.csv `
  --output artifacts/reproduced `
  --trial-limit 6 `
  --max-iterations 50 `
  --early-stopping-rounds 10
```

The reviewed CPU run took 482.94 seconds and records input checksums, dependency
versions, configurations, experiments, holdout metrics, feature schema, and
both final models.

## Batch inference and verification

```powershell
python -m airbnb_country.predict `
  --model artifacts/final `
  --user-id gxn3p5htnn `
  --output predictions.csv

python -m pytest -q --cov=airbnb_country
python -m ruff check .
node --check src/airbnb_country/static/app.js
```

The clean-environment suite contains 34 tests and enforces at least 80% code
coverage.

## Limitations and next steps

Session events have no timestamps, so pre-booking availability cannot be
verified. The API supports IDs in the committed feature lookup rather than
arbitrary live profiles. The booking model shows useful discrimination, but
the country model lacks non-US top-1 signal. More time should go toward
destination-specific behavioral and geographic features, timestamped
pre-booking events, external validation on future cohorts, probability
calibration, and a fairness/product-necessity review of sensitive attributes.
