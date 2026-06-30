# First Airbnb Booking Country — Model Report

## Overview

This project predicts one of 12 first-booking outcomes, including `NDF` (“no
destination found”), for 213,451 users. The implementation covers validated
data loading, reproducible exploration, feature engineering, measured model
iteration, a saved inference bundle, and a local web/API experience.

EDA found substantial imbalance: `NDF` represents 58.35% of users and `US`
29.22%. Age is missing for 41.22% and contains birth years and invalid values.
The 10.57M session events match only 73,815 labeled users (34.58%), all created
in 2014. `date_first_booking` was excluded because its missingness perfectly
reveals `NDF`.

## Approach and validation

Users were split by account creation date: train through April 2014 (182,810),
tune/select on May (14,895), and test once on June (15,746). A chronological
split better represents future signups and temporal drift than a random split.
NDCG@5 was the selection metric because the API exposes a ranked top five; log
loss broke ties. Top-1 accuracy, macro-F1, log loss, per-class metrics, and a
confusion matrix provide complementary evidence.

Features include cleaned age, missingness, signup/affiliate/device categories,
account and first-active calendar fields, and 118 bounded session aggregates.
Session vocabularies were fit only on the relevant training partition. I
compared a frequency baseline, sparse SGD logistic model, account-only
CatBoost, four unweighted CatBoost settings, and two class-balanced settings.
The balanced models were rejected because May NDCG@5 fell below 0.57.

## Final performance

| June holdout | NDCG@5 | Accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Frequency baseline | 0.825444 | 0.623269 | 0.063993 | 1.100085 |
| Account-only CatBoost | 0.838666 | 0.658961 | 0.106109 | 0.994917 |
| **Selected account + sessions** | **0.854652** | **0.702274** | **0.113969** | **0.926830** |

The selected depth-6 model improves ranking, accuracy, and log loss. However,
top-1 recall is nonzero only for `NDF` (89.27%) and `US` (54.99%); rare-country
performance remains inadequate. This is why macro-F1 stays low despite strong
aggregate gains.

## Run and next steps

Install with `python -m pip install -r requirements.txt`, launch with
`python -m airbnb_country.api`, then open `http://127.0.0.1:8000`. The committed
artifact serves known user IDs immediately.

With more time, I would obtain timestamped pre-booking sessions, evaluate
minority-aware objectives beyond global balancing, calibrate probabilities,
audit sensitive features, and monitor temporal coverage and label drift on a
genuinely future cohort. See the [appendix](reports/APPENDIX.md) for full
experiments, plots, assumptions, and reproducibility details.

