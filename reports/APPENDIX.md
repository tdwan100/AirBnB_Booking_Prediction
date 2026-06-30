# Technical Appendix

## Business target

The raw label contains ten named countries plus two sentinel outcomes:

- `NDF`: the user did not reach a destination.
- `other`: a booking occurred, but the country is not identified.

The booking model uses `country_destination != NDF` as its positive label,
including `other` because a booking occurred. The conditional country model
uses only AU, CA, DE, ES, FR, GB, IT, NL, PT, and US. This guarantees that the
API's `predicted_country` is a specific country.

## Exploratory analysis

| Finding | Evidence | Response |
|---|---:|---|
| Users | 213,451 unique IDs | Strict ID and schema validation |
| `NDF` | 124,543 (58.35%) | Separate booking-propensity task |
| `other` | 10,094 (4.73%) | Booking-positive, excluded from country labels |
| `US` among specific countries | 62,376 of 78,814 (79.14%) | Frequency baseline and macro-F1 |
| Missing age | 87,990 (41.22%) | Missingness flag and imputation |
| Session events | 10,567,737 | DuckDB aggregation |
| Labeled users with sessions | 73,815 (34.58%) | Zero aggregates plus presence flag |
| Session vocabulary | 359 actions, 155 details, 10 types, 14 devices | Fit-scoped bounded categories |

`date_first_booking` is absent for every `NDF` row and present for every other
target. It is a direct target proxy and never enters either model.

![Target distribution](eda/figures/target_distribution.png)

![Missingness](eda/figures/missingness.png)

![Temporal drift](eda/figures/temporal_drift.png)

![Session coverage](eda/figures/session_coverage.png)

## Features

Account features include normalized categories; age converted from birth-year
entries and invalidated outside 18–100; age-quality flags; account and
first-active calendar fields; and their date lag. Raw IDs, target, booking date,
and raw timestamps are excluded.

Session features include event counts, duration availability and distribution,
distinct counts, top-25 action/detail counts, action-type/device counts and
shares, other-category buckets, and session presence. Category vocabularies
are relearned for train, train-plus-May, and all-data refits without looking at
future labels.

## Chronological validation

| Partition | Booking propensity | Conditional country |
|---|---:|---:|
| Through 2014-04-30 | 182,810 | 68,552 |
| May 2014 tuning | 14,895 | 5,041 |
| June 2014 holdout | 15,746 | 5,221 |

The selected settings are determined on May, refit through May, and evaluated
once on June. Final serving models are subsequently refit on all eligible
labels.

## Booking propensity

| June holdout | ROC-AUC | Average precision | Accuracy @ .5 | Brier | Log loss |
|---|---:|---:|---:|---:|---:|
| Booking-rate baseline | 0.500000 | 0.376731 | 0.623269 | 0.236651 | 0.666272 |
| **CatBoost** | **0.833373** | **0.747824** | **0.770037** | **0.159317** | **0.487742** |

![Booking holdout](model/booking_holdout.png)

## Conditional-country experiments

All candidate metrics below are May results:

| Candidate | NDCG@5 | Accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Country frequency | 0.866161 | 0.780797 | 0.087691 | 0.951030 |
| SGD logistic | 0.860304 | 0.773458 | 0.087265 | 1.464932 |
| Account-only CatBoost | 0.866145 | 0.780797 | 0.087691 | 0.944676 |
| **CatBoost d6/lr .08/L2 3** | **0.866163** | **0.780797** | **0.087691** | **0.939161** |
| CatBoost d8/lr .05/L2 3 | 0.866092 | 0.780797 | 0.087691 | 0.953045 |
| CatBoost d8/lr .08/L2 8 | 0.866022 | 0.780797 | 0.087691 | 0.941923 |
| CatBoost d10/lr .03/L2 8 | 0.866057 | 0.780797 | 0.087691 | 1.027336 |
| Balanced CatBoost d6 | 0.346051 | 0.119222 | 0.038700 | 2.282022 |
| Balanced CatBoost d8 | 0.424609 | 0.116247 | 0.033840 | 2.289653 |

![May country comparison](model/experiment_ndcg.png)

Full balancing overcorrects the country priors and harms every reported
selection metric. More complex unweighted trees add little beyond frequency.

## Conditional-country holdout

| June holdout | NDCG@5 | Accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| **Country frequency** | **0.875611** | **0.800038** | **0.088891** | 0.891508 |
| Account-only CatBoost | 0.875539 | **0.800038** | **0.088891** | 0.888480 |
| Session CatBoost | 0.875528 | **0.800038** | **0.088891** | **0.884174** |

![Country holdout](model/holdout_comparison.png)

All three models choose `US` for every top-1 row. The selected CatBoost model
slightly improves log loss, indicating probability refinement, but it does not
demonstrate non-US top-1 discrimination.

![Country confusion matrix](model/confusion_matrix.png)

![Country recall](model/per_class_recall.png)

## Artifacts and assumptions

The reviewed run used seed 42, six country trials, 50 maximum trees,
ten-round early stopping, and top-25 session categories. It completed in
482.936 seconds on CPU. Model version `742b48e4dff7` contains separate booking
and conditional-country CatBoost models plus a compressed target-free feature
lookup.

Session rows lack event timestamps, so the system cannot prove that every
event occurred before the first booking. The local API accepts known IDs rather
than arbitrary live profiles. The final models are refit on all labels for
serving; only the June holdouts represent offline generalization evidence.
