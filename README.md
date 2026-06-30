# Predict First Airbnb Booking Country

End-to-end multiclass machine learning system for predicting a new Airbnb
user's first-booking destination. The repository includes reproducible
exploration, leakage-safe feature engineering, chronological model selection,
an evaluated CatBoost artifact, batch inference, a FastAPI backend, and a
responsive local web interface.

## Result

The selected account-plus-session CatBoost model was tuned on May 2014 and
evaluated once on an untouched June 2014 holdout:

| June holdout | NDCG@5 | Top-1 accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Frequency baseline | 0.825444 | 0.623269 | 0.063993 | 1.100085 |
| Account-only CatBoost | 0.838666 | 0.658961 | 0.106109 | 0.994917 |
| **Selected CatBoost** | **0.854652** | **0.702274** | **0.113969** | **0.926830** |

The model improves NDCG@5 by 0.029208 and top-1 accuracy by 7.90 percentage
points over the frequency baseline. Session features add 0.015986 NDCG and
4.33 percentage points of accuracy over account-only CatBoost.

The low macro-F1 is important: top-1 predictions collapse to `NDF` and `US`,
with zero recall for rare destinations. See the [one-page report](REPORT.md)
and [technical appendix](reports/APPENDIX.md) for the complete evidence and
limitations.

## Run the application

Python 3.11–3.13 is supported. A compact final model and target-free lookup are
committed, so training is not required to launch the demo.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m airbnb_country.api
```

Open <http://127.0.0.1:8000>. Interactive API documentation is available at
<http://127.0.0.1:8000/docs>.

Example API call:

```powershell
$body = @{ user_id = "gxn3p5htnn" } | ConvertTo-Json
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/api/predict `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

The response contains the required top country plus five ranked probabilities:

```json
{
  "user_id": "gxn3p5htnn",
  "predicted_country": "NDF",
  "ranking": [
    {"country": "NDF", "probability": 0.6217},
    {"country": "US", "probability": 0.2582}
  ],
  "model_version": "c28a6debac46"
}
```

The API supports user IDs in the committed feature lookup. Unknown IDs return
HTTP 404; invalid requests return HTTP 422.

## Data and validation

Place the supplied files at `data/train_users.csv` and `data/sessions.csv`.
Raw CSVs are ignored by Git.

- 213,451 labeled users and 12 target classes.
- 10,567,737 session events; session history covers 73,815 labeled users.
- Train: through April 2014 (182,810 users).
- Tune and select: May 2014 (14,895 users).
- Final holdout: June 2014 (15,746 users).

Chronological validation simulates scoring later signups and exposes temporal
shift that a random split would hide. `date_first_booking` is excluded because
its missingness perfectly identifies `NDF`; IDs are lookup keys only.

The model uses cleaned account and timestamp features, native categorical
features, and bounded per-user session aggregates. Session vocabularies are
learned only from the current fit partition.

## Reproduce the analysis and model

Exploratory analysis:

```powershell
python -m airbnb_country.eda `
  --users data/train_users.csv `
  --sessions data/sessions.csv `
  --output reports/eda
```

Reproduce the reviewed six-trial run:

```powershell
python -m airbnb_country.train `
  --users data/train_users.csv `
  --sessions data/sessions.csv `
  --output artifacts/reproduced `
  --trial-limit 6 `
  --max-iterations 50 `
  --early-stopping-rounds 10
```

The reviewed run took 915 seconds on CPU. The command records source checksums,
dependency versions, configuration, all May experiments, holdout evidence,
model metadata, and the final feature lookup.

Generate report assets:

```powershell
python -m airbnb_country.reporting `
  --metrics artifacts/final/metrics.json `
  --output reports/model
```

Batch prediction:

```powershell
python -m airbnb_country.predict `
  --model artifacts/final `
  --user-id gxn3p5htnn `
  --output predictions.csv
```

## Verify

```powershell
python -m pytest -q --cov=airbnb_country
python -m ruff check .
node --check src/airbnb_country/static/app.js
```

The clean-environment suite contains 33 tests and enforces at least 80% code
coverage.

## Repository map

```text
src/airbnb_country/   data, features, modeling, inference, API, and UI
tests/                unit and end-to-end fixture tests
artifacts/final/      committed model, metadata, metrics, and feature lookup
reports/eda/          reproducible data summaries and plots
reports/model/        experiment, holdout, confusion, and per-class evidence
REPORT.md             concise business-facing report
reports/APPENDIX.md   technical details and plots
```

## Limitations

Session rows lack event timestamps, so the project cannot prove each event was
available before a first booking. The service demonstrates inference for known
IDs rather than arbitrary live users. Final-artifact predictions on labeled
users are in-sample demonstrations; June metrics are the unbiased offline
evidence. Probabilities are not calibrated, and protected attributes require a
fairness and product-necessity review before production use.
