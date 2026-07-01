# Technical Appendix

## Operational target

The prediction contract is fixed before modeling:

| Contract item | Definition |
|---|---|
| Prediction time | Account signup |
| Outcome horizon | First booking within 365 days |
| Offline benchmark | Raw 12-class `country_destination` |
| API output | Calibrated named-country rank conditional on booking |
| Class-specific costs | None |
| Session features | Prohibited without event timestamps |

The offline benchmark includes AU, CA, DE, ES, FR, GB, IT, NL, PT, US, `NDF`,
and `other`. This measures the complete funnel without hiding non-bookers.
The business API does not return `NDF` or `other` as countries.

Two secondary models answer narrower questions:

- Booking propensity: `country_destination != NDF`.
- Conditional country: one of ten named countries, after excluding both
  `NDF` and `other`.

The API returns booking propensity and the conditional named-country ranking
as separate quantities.

## Data analysis

| Finding | Evidence | Response |
|---|---:|---|
| Users | 213,451 unique IDs | Strict ID/schema checks |
| `NDF` | 124,543 (58.35%) | Frequency baseline and complete outcome |
| `other` | 10,094 (4.73%) | Retained by primary model |
| US among named outcomes | 62,376 of 78,814 (79.14%) | Per-class evidence; no forced rebalance |
| Missing age | 87,990 (41.22%) | Missing flag and model handling |
| Session events | 10,567,737 | Audit only; no serving features |
| Users with sessions | 73,815 (34.58%) | Coverage analyzed by cohort |
| Impossible booking-before-signup rows | 29 | Excluded from fit/evaluation |

`date_first_booking` is absent for every `NDF` row and present for every other
target, so it is a direct label proxy. It is used only to enforce the outcome
horizon and validate labels, never as a feature.

`language` is the selected interface language, not a user-location column.
It is associated with destination but is not deterministic:

| Pre-June language cohort | Same-language destination | Global rate | Cohort rate | Lift | US rate |
|---|---|---:|---:|---:|---:|
| French (`fr`) | FR | 6.44% | 18.36% | 2.85x | 67.23% |
| Spanish (`es`) | ES | 2.84% | 8.37% | 2.95x | 73.02% |

This supports using language as one feature, while rejecting a manual
language-to-country mapping. Full counts and rates are in
[`eda/language_destination_rates.csv`](eda/language_destination_rates.csv).

Session coverage is not missing at random:

| Account month | Session coverage |
|---|---:|
| Through December 2013 | 0% |
| January 2014 | 92.88% |
| February 2014 | 93.50% |
| March 2014 | 93.52% |
| April–June 2014 | 98.62–99.34% |

This instrumentation change makes overall 34.58% coverage misleading. More
importantly, the source has no event timestamps. Neither aggregated events nor
CSV row order can establish a signup-time or pre-booking snapshot. Sessions
are therefore excluded from all three serving models. Event counts are used
only after prediction to define diagnostic evaluation strata.

![Target distribution](eda/figures/target_distribution.png)

![Missingness](eda/figures/missingness.png)

![Temporal drift](eda/figures/temporal_drift.png)

![Session coverage](eda/figures/session_coverage.png)

## Signup feature processing

The 24 serving features:

- Normalize missing and unknown categorical values.
- Convert birth-year-like ages using account year.
- Invalidate age outside 18–100.
- Preserve age-missing and birth-year-quality flags.
- Derive account and first-active calendar components.
- Calculate first-active-to-account lag.
- Pass language as an ordinary categorical feature with no manual weight.

The matrix excludes user ID, target, booking date, raw timestamp strings, and
every session-derived field. CatBoost handles the mixed numeric/categorical
matrix without one-hot expansion or numeric scaling.

### Feature retention audit

Leakage and unavailable-as-of-signup fields are excluded by contract. Remaining
account fields are not dropped based on univariate correlation or in-sample
importance alone; categorical interactions can matter, and feature importance
does not estimate out-of-time generalization.

Predefined removals were compared on the four pre-June rolling folds using the
GPU backend:

| Task mean rolling log loss | Full 24 | No language | No browser | Neither |
|---|---:|---:|---:|---:|
| Direct outcome | **1.001983** | 1.003167 | 1.002717 | 1.002690 |
| Booking | 0.557923 | 0.558518 | **0.557172** | 0.557747 |
| Conditional country | **0.879925** | 0.880122 | 0.880436 | 0.880578 |

Language provides a small, consistent aggregate benefit and remains an
ordinary feature. Browser removal improves booking by 0.000752 on average but
worsens the direct and conditional tasks. For booking, removal helps in
February/March and hurts in April/May, so the apparent average gain is not
temporally stable. The shared full feature set is retained. Detailed folds are
in [`model/feature_ablation.csv`](model/feature_ablation.csv); model-specific
CatBoost importance is in
[`model/feature_importance.csv`](model/feature_importance.csv).

## Rolling model development

All choices use expanding folds before June:

| Validation | Training cutoff | Train | Validation |
|---|---|---:|---:|
| February 2014 | January 31 | 148,067 | 9,967 |
| March 2014 | February 28 | 158,034 | 12,058 |
| April 2014 | March 31 | 170,092 | 12,689 |
| May 2014 | April 30 | 182,781 | 14,895 |

Primary models are selected on mean rolling log loss, with NDCG@5 as the
tie-breaker:

| Primary candidate | Mean log loss | Accuracy | NDCG@5 | Macro-F1 |
|---|---:|---:|---:|---:|
| Frequency | 1.120137 | 0.613514 | 0.821530 | 0.063372 |
| SGD logistic | 1.022339 | 0.654982 | 0.836823 | 0.102969 |
| **CatBoost depth 6** | **1.005221** | 0.659729 | 0.838597 | 0.106805 |
| CatBoost depth 8 | 1.010284 | **0.660691** | **0.838960** | **0.107320** |

Depth 6 is selected because its probability quality is better and it is
simpler/faster. Its rolling best iterations are 72/75/75/75; the frozen final
count is 75.

### Seed sensitivity

| Seed | Mean rolling log loss |
|---:|---:|
| 17 | 1.004209 |
| 42 | 1.005221 |
| 97 | 1.005237 |

Standard deviation is 0.000481 for log loss and 0.000014 for accuracy. The
result is insensitive to CatBoost's random seed relative to temporal-fold
variation.

### Calibration

Scalar temperature is fitted only on concatenated rolling out-of-fold
predictions:

| Task | Temperature |
|---|---:|
| Primary outcome | 0.972562 |
| Booking propensity | 0.913769 |
| Conditional country | 0.965021 |

Temperatures and all model choices are frozen before June evaluation.

![Calibration](model/calibration.png)

## Final June outcome evidence

June contains 15,746 eligible users.

| Primary model | Accuracy | NDCG@5 | Top-5 recall | Macro-F1 | Log loss | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Frequency | 0.623269 | 0.825444 | **0.963292** | 0.063993 | 1.100070 | 0.541133 |
| **Signup CatBoost** | **0.661057** | **0.839368** | 0.963229 | **0.106862** | **1.008262** | **0.475296** |

Lift over frequency:

- +0.03779 accuracy.
- +0.01392 NDCG@5.
- +0.04287 macro-F1.
- −0.09181 log loss.

Three hundred bootstrap resamples give:

| Metric | 95% interval |
|---|---|
| Accuracy | 0.6535–0.6688 |
| NDCG@5 | 0.8348–0.8437 |
| Macro-F1 | 0.1055–0.1083 |
| Log loss | 0.9912–1.0271 |
| Top-label ECE | 0.0435–0.0560 |

Top-1 predictions are still limited to `NDF` and US:

| Class | Support | Recall | F1 |
|---|---:|---:|---:|
| `NDF` | 9,814 | 0.8384 | 0.7846 |
| US | 4,177 | 0.5221 | 0.4977 |
| Each other class | 19–711 | 0 | 0 |

The model is a meaningful complete-outcome improvement, not a solved
destination classifier.

![Primary confusion matrix](model/confusion_matrix.png)

![Primary class recall](model/per_class_recall.png)

## Secondary booking propensity

| June model | ROC-AUC | Avg. precision | Accuracy @ .5 | Precision @ .5 | Recall @ .5 | Log loss |
|---|---:|---:|---:|---:|---:|---:|
| Booking rate | 0.500000 | 0.376731 | 0.623269 | 0 | 0 | 0.666257 |
| **Signup CatBoost** | **0.760674** | **0.620283** | **0.715610** | **0.642048** | **0.553945** | **0.558923** |

Top-decile booking rate is 68.57%, versus 37.67% overall: 1.820× lift.
Bootstrap 95% intervals are 0.7531–0.7683 ROC-AUC, 0.6070–0.6343 average
precision, and 1.768–1.879 top-decile lift.

![Booking holdout](model/booking_holdout.png)

The 0.5 threshold is reported for comparability. A production action threshold
must be selected from intervention value and false-positive/false-negative
costs.

## Secondary conditional-country ranking

| June model | Accuracy | NDCG@5 | Top-5 recall | Macro-F1 | Log loss | Top-label ECE |
|---|---:|---:|---:|---:|---:|---:|
| Frequency | 0.800038 | 0.875611 | 0.947903 | 0.088891 | **0.891509** | **0.009200** |
| Account CatBoost | 0.800038 | **0.875736** | 0.947903 | 0.088891 | 0.901198 | 0.080368 |

Both models choose US for all 5,221 top-1 rows. CatBoost makes a negligible
ranking change and transfers calibration poorly to June. It remains available
as the requested business-facing ranking; its weak probability result is
reported rather than hidden, and no US logit or language bias is applied.

This is an argmax consequence of a 79.14% US named-booking prior and weak
destination-intent features, not a response-format bug. The API exposes five
ranked countries so alternatives remain visible, but CatBoost's NDCG@5 gain
over frequency is only 0.000126. That is too small to claim meaningful
personalization. Producing varied top-1 labels would require better intent
data or an explicit intervention utility; forcing diversity would bias the
prediction.

![Conditional confusion matrix](model/conditional_confusion_matrix.png)

## No-session and early-session audit

The signup model does not use sessions. June is stratified afterward by total
observed event count:

| Post-hoc stratum | Support | Outcome accuracy | Booking ROC-AUC | Booking ECE |
|---|---:|---:|---:|---:|
| No session rows | 104 | 0.8173 | 0.8693 | 0.1382 |
| 1–5 rows (“early” proxy) | 1,053 | 0.7588 | 0.7804 | 0.0826 |
| 6+ rows | 14,589 | 0.6529 | 0.7578 | 0.0215 |

The strata have very different base rates, and the no-session sample is too
small for a stable production conclusion. The 1–5 row group is explicitly a
proxy, not a valid as-of-time early-session cohort. Timestamped events are
required to build one.

Age-availability and gender subgroup metrics are in
[`model/subgroup_metrics.csv`](model/subgroup_metrics.csv). Use of age and
gender requires a product-necessity and fairness review.

## Artifacts and API

Model `04fa3e091a6d` contains:

- Direct 12-class CatBoost.
- Binary booking CatBoost.
- Ten-country conditional CatBoost.
- A 2.4 MB target-free account-feature lookup for 213,451 IDs.
- Model temperatures, metrics, intervals, folds, seeds, checksums, and runtime
  metadata.

The API accepts lookup IDs and returns a named-country ranking conditional on
booking, booking probability, and the account's language value. It never
returns `NDF` as a country. The direct 12-class model remains in the artifact
for offline evaluation. The API does not accept arbitrary raw profiles; a
production system needs an account-feature refresh pipeline.

Training supports `--task-type auto`, `CPU`, or `GPU`. Auto selects CatBoost
GPU training when CUDA hardware is available; a fit was verified on the local
RTX 4070. The committed reviewed artifact used CPU, and a GPU rebuild must
regenerate metrics because GPU floating-point reductions may differ slightly.

## Rejected complexity and next data

Earlier experiments used session aggregation, ordered text, SVD, clusters,
destination affinities, LambdaRank, a GRU, and a manually biased US/non-US
hierarchy. They are retained as optional historical code but removed from the
default dependency, training, artifact, and serving paths.

The reason is methodological, not merely computational: the session file
lacks event time, row order is not a guaranteed journey, and the available
fields lack explicit destination intent. The biased hierarchy traded 116
correct US predictions for 31 correct French predictions and substantially
worsened log loss.

Next data should be timestamped and pre-booking:

- Searched listing country and coordinates.
- Map viewport and destination filters.
- Listing/message geography.
- Search dates and trip characteristics.

Only after those fields exist is additional sequence or ranking complexity
likely to create business value. A genuinely external future cohort is still
needed because June appeared in older repository experiments, even though the
redesigned pipeline prevents June from influencing current selection.
