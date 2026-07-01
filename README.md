# Predict First Airbnb Booking Country

End-to-end Python system for predicting a new user's first-booking country
from information available **at account signup**.

## Prediction contract

- **Prediction time:** account signup.
- **Outcome horizon:** first booking within 365 days.
- **Offline benchmark:** the raw 12-class `country_destination` outcome: AU,
  CA, DE, ES, FR, GB, IT, NDF, NL, PT, US, or `other`.
- **Business-facing output:** a calibrated ten-country ranking conditional on
  the user booking; `NDF` is never returned as a country.
- **Serving features:** 24 account, signup, affiliate, device, browser, age,
  and calendar features available at signup.
- **Session policy:** the supplied session events have no timestamps, so they
  cannot be proven pre-booking and never enter a serving model.
- **Decision policy:** calibrated conditional-country probability argmax. No
  class-specific costs, class balancing, language rule, or post-hoc country
  bias is applied.

The service exposes two account-only predictions:

1. Probability that the user books rather than ending as `NDF`.
2. A ten-country ranking conditional on booking a named destination.

The direct 12-class CatBoost remains the primary methodological benchmark
because it evaluates the complete funnel without hiding `NDF`. It is not the
API response because `NDF` is not a country and does not satisfy the serving
use case.

## June final-cohort results

### Primary 12-class outcome

| Model | Accuracy | NDCG@5 | Top-5 recall | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|---:|
| Frequency baseline | 0.623269 | 0.825444 | **0.963292** | 0.063993 | 1.100070 |
| **Signup CatBoost** | **0.661057** | **0.839368** | 0.963229 | **0.106862** | **1.008262** |

The direct model adds 3.78 accuracy points and reduces log loss by 0.09181.
Its 95% bootstrap intervals are 0.6535–0.6688 accuracy, 0.8348–0.8437 NDCG@5,
and 0.9912–1.0271 log loss. Top-1 predictions remain limited to `NDF` and
`US`; the model improves the complete outcome but does not solve minority
destination discrimination.

### Secondary booking propensity

| Model | ROC-AUC | Avg. precision | Accuracy @ .5 | Log loss | Top-decile lift |
|---|---:|---:|---:|---:|---:|
| Booking-rate baseline | 0.500000 | 0.376731 | 0.623269 | 0.666257 | 1.000 |
| **Signup CatBoost** | **0.760674** | **0.620283** | **0.715610** | **0.558923** | **1.820** |

ROC-AUC has a 95% bootstrap interval of 0.7531–0.7683. This model is useful
for funnel prioritization, but the 0.5 threshold is descriptive rather than a
business-cost optimum.

### Secondary conditional country

| Model | Accuracy | NDCG@5 | Macro-F1 | Log loss | Top-label ECE |
|---|---:|---:|---:|---:|---:|
| Frequency | **0.800038** | 0.875611 | **0.088891** | **0.891509** | **0.009200** |
| Account CatBoost | **0.800038** | **0.875736** | **0.088891** | 0.901198 | 0.080368 |

Both models choose US for every top-1 row. CatBoost changes personalized
rankings slightly but does not beat frequency on probability quality. It is
retained as the requested transparent conditional ranking model; the previous
manually biased US/non-US hierarchy is no longer served.

The 100% US result is specifically the top-1 argmax. Alternative countries
still appear in the top-five response, but the NDCG gain over frequency is
only 0.00013. This is not strong evidence of useful destination
personalization. The API exposes the ranking honestly; it does not force
non-US winners to create cosmetic diversity.

`language` is already a regularized CatBoost categorical feature. It is useful
but is not treated as location or manually weighted. In pre-June named-booking
data, French-language users booked FR 18.4% of the time (2.85x the 6.4% global
rate) but booked US 67.2%; Spanish-language users booked ES 8.4% (2.95x the
2.8% global rate) but booked US 73.0%. A deterministic language-country rule
would therefore be badly wrong. Reproducible rates are in
`reports/eda/language_destination_rates.csv`.

Feature retention is validation-based rather than driven by univariate
correlation or in-sample importance:

| GPU rolling log loss | Full | Without language | Without browser |
|---|---:|---:|---:|
| Direct outcome | **1.00198** | 1.00317 | 1.00272 |
| Booking | 0.55792 | 0.55852 | **0.55717** |
| Conditional country | **0.87992** | 0.88012 | 0.88044 |

Language helps all three tasks slightly, so it is retained without special
weighting. Removing browser helps booking by only 0.00075 on average, worsens
both destination tasks, and the booking effect reverses in the two latest
folds. That is not stable evidence for global removal. Full fold results and
model-specific importance are in `reports/model/feature_ablation.csv` and
`reports/model/feature_importance.csv`.

See the [one-page report](REPORT.md) and
[technical appendix](reports/APPENDIX.md).

## Validation design

Model and calibration choices use four expanding-window folds:

| Validation month | Earlier training users | Validation users |
|---|---:|---:|
| February 2014 | 148,067 | 9,967 |
| March 2014 | 158,034 | 12,058 |
| April 2014 | 170,092 | 12,689 |
| May 2014 | 182,781 | 14,895 |

June is opened after architecture, iteration count, temperature, and decision
policy are frozen. It contains 15,746 users. The repository previously used
June in older experiments, so an external future cohort is still required for
a genuinely never-observed production test; the current code prevents June
from participating in the redesigned selection path.

Depth-6 and depth-8 CatBoost models were compared on mean rolling log loss.
Depth 6 won (1.00522 versus 1.01028). Seeds 17, 42, and 97 give only 0.000481
standard deviation in rolling log loss and 0.000014 in accuracy. Scalar
temperature calibration is fitted from rolling out-of-fold predictions.

Three hundred bootstrap resamples produce final confidence intervals. Full
fold, calibration, lift, seed, class, and subgroup evidence is stored in
`artifacts/final/metrics.json` and generated under `reports/model/`.

## Data analysis and leakage controls

- 213,451 unique users and 10,567,737 session events.
- `NDF` is 58.35% of users; US is 79.14% of named-country outcomes.
- Age is 41.22% missing and contains invalid values and birth years.
- Session coverage changes from 0% through December 2013 to 93–99% in 2014.
- `date_first_booking` perfectly reveals `NDF` and is excluded from features.
- Twenty-nine impossible labels whose booking predates signup are excluded
  from model fitting and evaluation but remain available for inference.
- IDs are lookup keys only.
- Session event counts are used only to define post-hoc audit strata. They are
  never features.

Generate EDA evidence:

```powershell
python -m airbnb_country.eda `
  --users data/train_users.csv `
  --sessions data/sessions.csv `
  --output reports/eda
```

## Subgroup evidence

The June signup model is evaluated by later observed activity:

| Post-hoc group | Users | Outcome accuracy | Booking ROC-AUC |
|---|---:|---:|---:|
| No session rows | 104 | 0.8173 | 0.8693 |
| 1–5 rows (“early” proxy) | 1,053 | 0.7588 | 0.7804 |
| 6+ rows | 14,589 | 0.6529 | 0.7578 |

These are diagnostic strata, not inference features. The no-session group is
small and its metrics are uncertain. A real early-session model requires
event timestamps and a fixed as-of window.

Metrics are also recorded by age availability and gender. These attributes
should be reviewed for product necessity and fairness before production use.

## Run locally

Python 3.11–3.13 is supported. The committed artifact starts without
retraining:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m airbnb_country.api
```

Open <http://127.0.0.1:8000> for the responsive prediction dashboard. It
includes a dataset-user workflow, booking-propensity gauge, calibrated top-five
country ranking, model status, and methodology context. API documentation is
at <http://127.0.0.1:8000/docs>.

```powershell
$body = @{ user_id = "g3z67e37mb" } | ConvertTo-Json
Invoke-RestMethod `
  -Uri http://127.0.0.1:8000/api/predict `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

The response contains:

- `predicted_country` and calibrated conditional `country_ranking`.
- `booking_probability`.
- `input_language`, explicitly an interface-language signal rather than a
  location claim.
- Prediction time, horizon, and model version.

Neither `NDF` nor `other` can appear in `predicted_country`.

Unknown IDs return HTTP 404. Inference is limited to IDs in the target-free
account-feature lookup, as allowed by the assignment.

### Data and inference provenance

The assignment identifies the supplied CSVs as synthetic Airbnb data; this
repository does not represent them as production Airbnb records. Within that
constraint, the application contains no mock prediction path:

- `/api/sample-user` returns an ID from the persisted feature store generated
  from `train_users.csv`.
- Booking likelihood and country rankings come directly from the persisted
  CatBoost models and stored calibration temperatures.
- `/api/model-evidence` reads evaluation values from the artifact's
  `metrics.json`; the frontend does not hardcode performance scores.
- Input SHA-256 fingerprints are stored in artifact metadata and checked
  against the supplied CSVs during review.
- Files under `tests/fixtures/` are isolated unit-test inputs and are never
  loaded by the API or production artifact.

## Reproduce training and reports

```powershell
python -m airbnb_country.train `
  --users data/train_users.csv `
  --sessions data/sessions.csv `
  --output artifacts/signup-rebuild `
  --task-type auto

python -m airbnb_country.reporting `
  --metrics artifacts/signup-rebuild/metrics.json `
  --output reports/generated

python -m airbnb_country.feature_audit `
  --users data/train_users.csv `
  --artifact artifacts/final `
  --output reports/model `
  --task-type auto

python -m airbnb_country.predict `
  --model artifacts/final `
  --user-id g3z67e37mb `
  --output predictions.csv
```

The reviewed run took 1,764.651 seconds. Input checksums, exact configuration,
temperatures, metrics, runtime versions, and model version `04fa3e091a6d` are
recorded in `artifacts/final`. That committed artifact was trained on CPU.
`--task-type auto` now selects a detected CUDA GPU; this workstation's RTX 4070
was verified with a CatBoost GPU fit. Use `--task-type CPU` to reproduce the
reviewed backend exactly. GPU training can produce small floating-point
differences, so metrics must be regenerated after a GPU rebuild.

## Verification

```powershell
python -m pytest -q --cov=airbnb_country
python -m ruff check .
node --check src/airbnb_country/static/app.js
```

The core install excludes archived LightGBM/PyTorch destination experiments.
Install `.[experiments]` only to inspect them; they are not part of training or
serving because added model complexity did not create destination intent.

## Limitations and next steps

The primary model improves the complete outcome but predicts only `NDF` and
`US` at top 1. The conditional model does not beat frequency calibration.
Further model complexity is not the priority. The next useful data is
timestamped pre-booking intent: searched listing country, map geography,
destination filters, listing coordinates, and message/listing location.

Production work also needs a truly external future cohort, a feature-store
refresh path for new IDs, business-cost thresholding for booking actions,
drift monitoring, and fairness/product-necessity review.
