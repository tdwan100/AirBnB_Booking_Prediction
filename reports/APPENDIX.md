# Technical Appendix

## Exploratory analysis

The validated user input has 213,451 unique rows, 16 columns, account creation
dates from 2010-01-01 through 2014-06-30, and 12 target classes.

| Finding | Evidence | Modeling response |
|---|---:|---|
| `NDF` prevalence | 124,543 users (58.35%) | Ranking metric plus macro-F1 and per-class review |
| `US` prevalence | 62,376 users (29.22%) | Frequency baseline required |
| Missing age | 87,990 users (41.22%) | Missingness indicator and median handling |
| Birth-year-like age | 779 users | Convert relative to account year |
| Other invalid age | Below 18 or above 100 | Replace with missing rather than clip |
| Session events | 10,567,737 | DuckDB scan rather than full pandas load |
| Labeled users with sessions | 73,815 (34.58%) | Zero aggregates plus `session_present` |
| Null session user events | 34,496 | Exclude and count |
| Session categories | 359 actions, 155 details, 10 types, 14 devices | Bounded training-only vocabularies |

`date_first_booking` is present for every booking target and absent for every
`NDF` row. It is therefore a direct target proxy and never enters a feature
matrix. The unique user ID is used only for joins and lookup.

![Target distribution](eda/figures/target_distribution.png)

![Missingness](eda/figures/missingness.png)

![Temporal volume and target drift](eda/figures/temporal_drift.png)

![Session coverage over time](eda/figures/session_coverage.png)

Machine-readable EDA outputs are in [`reports/eda`](eda/).

## Feature engineering

Account features include normalized categorical values, cleaned age and
quality flags, account year/month/day/week/weekday, first-active
year/month/day/weekday/hour, and the lag between first activity and account
creation. Raw dates, target, booking date, and ID are excluded.

Session features include event and observed-duration counts, missing-duration
rate, sum/mean/median/standard deviation/max/p95 duration, distinct activity
counts, top-25 action and detail counts, action-type and device
counts/proportions, “other” buckets, and a session-presence indicator. Top
values are relearned from train, train-plus-tune, and all-data fit scopes as
appropriate.

## Validation design

| Partition | Dates | Users | Purpose |
|---|---|---:|---|
| Train | Through 2014-04-30 | 182,810 | Fit preprocessing and candidate models |
| Tune | 2014-05-01–2014-05-31 | 14,895 | Hyperparameter selection by NDCG@5 |
| Holdout | 2014-06-01–2014-06-30 | 15,746 | One-time final evaluation |

After May selection, the chosen settings were refit through May and evaluated
once on June. The final serving model was then refit on all labels. June
results were not used to change settings.

NDCG@5 rewards placing the single true destination near the top of the ranked
list. Accuracy describes the required top country, macro-F1 exposes class
collapse, and log loss evaluates the entire probability vector.

## Model iteration

All candidate metrics below are from May:

| Candidate | Features | NDCG@5 | Accuracy | Macro-F1 | Log loss |
|---|---|---:|---:|---:|---:|
| Frequency | None | 0.819248 | 0.613696 | 0.063384 | 1.136609 |
| SGD logistic | Account + sessions | 0.841246 | 0.679490 | 0.106833 | 1.221654 |
| CatBoost account-only | Account | 0.833917 | 0.653441 | 0.105929 | 1.029231 |
| **CatBoost d6/lr .08/L2 3** | **Account + sessions** | **0.848543** | **0.692716** | **0.113716** | **0.967095** |
| CatBoost d8/lr .05/L2 3 | Account + sessions | 0.848417 | 0.692447 | 0.114394 | 0.990322 |
| CatBoost d8/lr .08/L2 8 | Account + sessions | 0.847924 | 0.690567 | 0.113497 | 0.967875 |
| CatBoost d10/lr .03/L2 8 | Account + sessions | 0.847695 | 0.690433 | 0.114259 | 1.098527 |
| Balanced CatBoost d6 | Account + sessions | 0.565590 | 0.437194 | 0.085119 | 2.268345 |
| Balanced CatBoost d8 | Account + sessions | 0.517510 | 0.403894 | 0.085221 | 2.316035 |

Global balanced weighting was rejected: it overcorrected class priors and
degraded the primary and secondary metrics. Greater depth increased runtime
without improving ranking. The SGD model showed that a sparse linear approach
was useful but less effective than native categorical trees.

![May model comparison](model/experiment_ndcg.png)

## Holdout evidence and ablation

| June holdout | NDCG@5 | Accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Frequency | 0.825444 | 0.623269 | 0.063993 | 1.100085 |
| Account-only CatBoost | 0.838666 | 0.658961 | 0.106109 | 0.994917 |
| **Selected account + sessions** | **0.854652** | **0.702274** | **0.113969** | **0.926830** |

![June holdout comparison](model/holdout_comparison.png)

The selected model's nonzero top-1 recall is limited to `NDF` (0.8927) and
`US` (0.5499). All ten remaining targets have zero top-1 recall. NDCG@5 is
higher because the correct rare country can still appear lower in the top-five
ranking.

![Normalized confusion matrix](model/confusion_matrix.png)

![Per-class recall](model/per_class_recall.png)

The exact tables are stored in [`reports/model`](model/), and complete nested
metrics are stored in [`artifacts/final/metrics.json`](../artifacts/final/metrics.json).

## Reproducibility and serving assumptions

The reviewed run used seed 42, six trials, 50 maximum trees, ten-round early
stopping, and top-25 session categories. It completed in 915.01 seconds on CPU.
The artifact records SHA-256 checksums for both raw inputs and runtime library
versions. Model version `c28a6debac46` contains a 334 KB CatBoost model and an
8.1 MB compressed feature lookup.

Session records contain no event timestamp. This project assumes supplied
session history is available at scoring time, but cannot prove that every event
precedes the first booking. A production design needs event-time filtering.
The API accepts only IDs in the lookup because no live profile/session feature
service is provided. The all-data artifact is for serving; only June metrics
should be interpreted as offline generalization evidence.

