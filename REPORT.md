# First Airbnb Booking Country — Model Report

## Objective and data

The service must return a country, so I separated two questions: **will this
user book?** and, **conditional on booking, which specific country is most
likely?** `NDF` is used only as the negative booking outcome; `NDF` and `other`
are excluded from the country classifier and can never be returned as
`predicted_country`.

The data contains 213,451 users and 10.57M session events. EDA found `NDF` at
58.35%, missing age at 41.22%, anomalous birth-year-style ages, temporal drift,
and session history for only 34.58% of labeled users. `date_first_booking` was
removed because its missingness perfectly reveals `NDF`.

## Approach and validation

Validation follows account creation time. The booking model uses 182,810 users
through April, 14,895 in May for tuning, and 15,746 in the untouched June
holdout. After removing `NDF` and `other`, the country model uses 68,552/5,041/
5,221 users respectively.

Features include cleaned account attributes, calendar fields, and 118 bounded
session aggregates. Session vocabularies are fit only on the applicable
temporal training scope. Country experiments include frequency, SGD logistic,
account-only CatBoost, four unweighted CatBoost settings, and two balanced
settings. May NDCG@5 selects the country model; booking quality is measured
with ROC-AUC, average precision, log loss, Brier score, and accuracy.

## June performance

| Booking model | ROC-AUC | Avg. precision | Accuracy | Log loss |
|---|---:|---:|---:|---:|
| Rate baseline | 0.500000 | 0.376731 | 0.623269 | 0.666272 |
| **CatBoost** | **0.833373** | **0.747824** | **0.770037** | **0.487742** |

| Conditional country | NDCG@5 | Accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Frequency | **0.875611** | **0.800038** | **0.088891** | 0.891508 |
| Selected CatBoost | 0.875528 | **0.800038** | **0.088891** | **0.884174** |

The booking model adds meaningful signal. The country model improves
probability fit slightly but not ranking or top-1 prediction: it predicts `US`
for every June row because `US` is 80.0% of known-country bookings. This
negative result is more defensible than presenting `NDF` as a destination or
claiming the 80% accuracy demonstrates country discrimination.

## Run and next steps

Install with `python -m pip install -r requirements.txt`, run
`python -m airbnb_country.api`, and open `http://127.0.0.1:8000`. The response
contains `booking_probability`, a real `predicted_country`, and five conditional
country probabilities.

Next work should prioritize timestamped pre-booking events, geographic intent
signals, minority-country evaluation, probability calibration, future-cohort
validation, and sensitive-feature review. Full experiments and plots are in
the [appendix](reports/APPENDIX.md).
