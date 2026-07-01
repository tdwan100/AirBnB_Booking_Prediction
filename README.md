# Predict First Airbnb Booking Country

Working end-to-end Python solution with a local frontend, FastAPI backend,
reproducible analysis and training code, committed model artifacts, and
artifact-backed inference.

Start with the [one-page model report](REPORT.md). Detailed methodology,
plots, class-level results, and rejected experiments are in the
[technical appendix](reports/APPENDIX.md). A plain-language, end-to-end
walkthrough and interview question bank is in the
[presentation guide](PRESENTATION_GUIDE.md).

## Bottom line

The system is functional, reproducible, and honest about what the supplied
data can support:

- The booking-propensity model is useful for ranking users: June ROC-AUC is
  **0.7607**, versus 0.5000 for the constant baseline.
- The direct 12-class outcome model improves accuracy from **0.6233 to
  0.6611** and log loss from **1.1001 to 1.0083**.
- The named-country model is **not decision-ready**. It predicts US at top 1
  for every June user, matching the frequency baseline's 0.8000 accuracy and
  producing worse log loss (0.9012 versus 0.8915).

The API still returns the required country prediction and calibrated ranking,
but the country result should be treated as a prototype. The repository does
not force non-US predictions to create cosmetic diversity.

## What is included

| Requirement | Implementation |
|---|---|
| Data analysis | Reproducible EDA in `src/airbnb_country/eda.py`; generated evidence in `reports/eda/` |
| Preprocessing and features | Leakage-safe account features in `features.py`; age cleaning, category normalization, and calendar features |
| Model development | Frequency and SGD baselines; direct, booking, and conditional-country CatBoost models; feature ablations |
| Validation | Four expanding temporal folds for selection and calibration; June held out from the redesigned selection path; bootstrap intervals and seed sensitivity |
| Inference | Versioned CatBoost artifacts and target-free feature lookup in `artifacts/final/` |
| Backend | FastAPI endpoints for health, evidence, sample lookup, and prediction |
| Frontend | Responsive local prediction dashboard served by FastAPI |
| Documentation | This runbook, [one-page report](REPORT.md), and [appendix](reports/APPENDIX.md) |
| Verification | 50 tests, 88% coverage, Ruff checks, and JavaScript syntax validation |

## Run locally

Python 3.11–3.13 is supported. The committed artifact runs without retraining.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m airbnb_country.api
```

Open:

- Frontend: <http://127.0.0.1:8000>
- Interactive API documentation: <http://127.0.0.1:8000/docs>
- Health check: <http://127.0.0.1:8000/api/health>

If port 8000 is already occupied, stop the existing process or launch on
another port:

```powershell
python -m uvicorn airbnb_country.api:app --host 127.0.0.1 --port 8001
```

## Prediction API

`POST /api/predict` accepts a known `user_id`:

```powershell
$body = @{ user_id = "gxn3p5htnn" } | ConvertTo-Json
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/api/predict `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

The committed artifact currently returns:

```json
{
  "user_id": "gxn3p5htnn",
  "prediction_time": "account signup",
  "outcome_horizon_days": 365,
  "input_language": "en",
  "booking_probability": 0.3760809616527717,
  "predicted_country": "US",
  "country_ranking": [
    {"country": "US", "probability": 0.5510859521423952},
    {"country": "FR", "probability": 0.12667031773536516},
    {"country": "IT", "probability": 0.07413506524631996},
    {"country": "ES", "probability": 0.06945657989322804},
    {"country": "GB", "probability": 0.05498196562101716}
  ],
  "model_version": "04fa3e091a6d"
}
```

The API performs lookup-based inference because the requested input contains
only `user_id`. The feature store contains the supplied 213,451 users. Unknown
IDs return HTTP 404; a production service would need an upstream feature
refresh path for newly created IDs.

## Prediction contract

| Item | Definition |
|---|---|
| Prediction time | Account signup |
| Outcome horizon | First booking within 365 days |
| API country output | Highest calibrated probability among ten named countries |
| Booking output | Calibrated probability that `country_destination != NDF` |
| Serving features | 24 account, signup, affiliate, device, browser, age, and calendar fields |
| Excluded | Target, booking date, user ID as a feature, and all session-derived fields |

The direct 12-class model retains `NDF` and `other` for honest offline
evaluation. The API excludes them because neither is a country.

The supplied session file has no event timestamp. Its events cannot be proven
to exist at signup or before booking, so sessions are used only for EDA and
post-hoc subgroup audits—not model features.

## Data and modeling

Key EDA findings:

- 213,451 unique users and 10,567,737 session events.
- `NDF` represents 58.35% of users.
- US represents 79.14% of named-country outcomes.
- Age is 41.22% missing and contains birth years and invalid values.
- Session coverage changes from 0% before 2014 to 93–99% in 2014.
- Twenty-nine booking-before-signup rows are excluded from fitting and
  evaluation.

Model choices were made on four expanding validation months
(February–May 2014). June contains 15,746 eligible users and is opened only
after architecture, iteration count, and calibration are frozen. The primary
selection metric is rolling log loss, with NDCG@5 as the tie-breaker.

June is not a special modeling month. It is simply the latest complete
account-creation month in the supplied data, so it serves as the final
chronological cohort after the February–May development folds.

Measured iterations include:

- Frequency and SGD logistic baselines.
- Depth-6 and depth-8 direct CatBoost models.
- Separate booking and conditional-country CatBoost models.
- Three-seed sensitivity analysis.
- Language and browser feature-removal audits.
- Earlier session/ranking/sequence experiments retained as archived optional
  code, but rejected from serving because they lacked valid event timing or
  material destination lift.

## Final June results

| Task | Baseline | Selected model | Business interpretation |
|---|---:|---:|---|
| Direct outcome accuracy | 0.6233 | **0.6611** | Real complete-funnel improvement |
| Direct outcome NDCG@5 | 0.8254 | **0.8394** | Modest ranking improvement |
| Booking ROC-AUC | 0.5000 | **0.7607** | Useful ranking signal |
| Booking log loss | 0.6663 | **0.5589** | Better probability quality |
| Named-country accuracy | **0.8000** | **0.8000** | No top-1 improvement |
| Named-country log loss | **0.8915** | 0.9012 | Model is worse than frequency |

Full intervals, calibration, class recall, lift, seeds, and subgroup results
are in `artifacts/final/metrics.json` and `reports/model/`.

## Fresh-data lifecycle

Training and serving are deliberately separate:

```text
New labeled CSVs → validate and train → versioned artifact → API loads artifact
```

To rebuild from a new delivery that follows the same schema:

```powershell
python -m airbnb_country.train `
  --users path/to/train_users.csv `
  --sessions path/to/sessions.csv `
  --output artifacts/new-run `
  --task-type auto

$env:AIRBNB_ARTIFACT_DIR = "artifacts/new-run"
python -m airbnb_country.api
```

The API does not retrain on startup. Retraining a roughly 30-minute model every
time a web process restarts would be slow and unsafe. The current repository
supports explicit re-ingestion and artifact generation, as allowed by the
assignment, but does not include a scheduler, automatic quality gate, or
automatic artifact promotion. Those would be required for a fully automated
production MLOps pipeline.

## Reproduce training and reports

```powershell
python -m airbnb_country.eda `
  --users data/train_users.csv `
  --sessions data/sessions.csv `
  --output reports/eda

python -m airbnb_country.train `
  --users data/train_users.csv `
  --sessions data/sessions.csv `
  --output artifacts/signup-rebuild `
  --task-type auto

python -m airbnb_country.reporting `
  --metrics artifacts/signup-rebuild/metrics.json `
  --output reports/generated

python -m airbnb_country.predict `
  --model artifacts/final `
  --user-id gxn3p5htnn `
  --output predictions.csv
```

`--task-type auto` uses a detected CUDA GPU; `--task-type CPU` reproduces the
backend used for the committed reviewed artifact. GPU reductions can produce
small numeric differences, so regenerated metrics must accompany a GPU
rebuild.

## Verification

```powershell
python -m pytest -q --cov=airbnb_country
python -m ruff check .
node --check src/airbnb_country/static/app.js
```

The assignment identifies the supplied CSVs as synthetic. Predictions,
frontend evidence, and sample IDs come from the committed artifacts generated
from those files; test fixtures under `tests/fixtures/` are never used by the
serving path.

## Known gaps and next steps

The primary limitation is missing destination intent. More model complexity
did not fix top-1 country personalization. The next useful data would be
timestamped, pre-booking search geography, listing coordinates, map viewport,
destination filters, and message/listing location.

Production work would also require arbitrary-new-user feature ingestion, an
external future cohort, drift monitoring, action-specific cost thresholds,
and a fairness/product-necessity review of age and gender.
