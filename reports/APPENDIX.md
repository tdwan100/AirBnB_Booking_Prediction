# Technical Appendix

## Business target

The raw label has ten named countries plus two sentinels:

- `NDF`: the user did not reach a booking destination.
- `other`: a booking occurred, but the country is not identified.

The booking model uses `country_destination != NDF` as its positive label,
including `other`. The conditional model uses only AU, CA, DE, ES, FR, GB, IT,
NL, PT, and US. The API therefore returns a real country and reports booking
propensity separately.

## Exploratory analysis

| Finding | Evidence | Modeling response |
|---|---:|---|
| Users | 213,451 unique IDs | Strict ID/schema checks |
| `NDF` | 124,543 (58.35%) | Separate booking-propensity task |
| `other` | 10,094 (4.73%) | Booking-positive; excluded from countries |
| US among named countries | 62,376 of 78,814 (79.14%) | Frequency anchor and macro-F1 |
| Missing age | 87,990 (41.22%) | Missing flag and model imputation |
| Session events | 10,567,737 | Memory-bounded DuckDB scans |
| Users with sessions | 73,815 (34.58%) | Zero aggregates plus presence flag |
| Raw session vocabulary | 359 actions, 155 details, 10 types, 14 devices | Fit-scoped bounded categories |

`date_first_booking` is absent for every `NDF` row and present for every other
target, so it is a direct target proxy and never enters either model. EDA also
checks malformed values, age anomalies, target imbalance, monthly volume and
label drift, session coverage, and target/session relationships.

![Target distribution](eda/figures/target_distribution.png)

![Missingness](eda/figures/missingness.png)

![Temporal drift](eda/figures/temporal_drift.png)

![Session coverage](eda/figures/session_coverage.png)

## Preprocessing and engineered features

Account features normalize categorical missing/unknown values; convert
birth-year-style ages; invalidate ages outside 18–100; preserve age-quality
flags; derive account and first-active calendar components; and calculate
their date lag. IDs, target, booking date, and raw timestamps are excluded.

Session aggregates contain event and distinct-category counts, duration
availability and distribution, top-25 action/detail counts, action-type/device
counts and shares, “other” buckets, and session presence. Category
vocabularies are relearned for train, train-plus-May, and all-data refits.

The creative iteration adds:

1. **Ordered journeys.** Session rows are contiguous by user in the supplied
   file, so source order reconstructs each user's last 500
   action-detail/action-type tokens.
2. **Sequence geometry.** Train-scoped TF-IDF unigrams/bigrams (3,535 retained
   terms) feed 32 SVD dimensions explaining 73.60% of variance and 24 K-means
   journey clusters.
3. **Smoothed destination affinities.** Training-only Bayesian tables estimate
   country lift for language, first-active hour, month, affiliate source,
   device, app, journey cluster, and selected interactions.
4. **Candidate-country rows.** Each user becomes ten ranking rows containing
   the candidate prior, language compatibility, and group-specific affinities.

The affinity idea is supported by descriptive pockets—French-language users
book FR at 18.2%, Italian-language users book IT at 19.6%, and Dutch-language
users book NL at 13.8%—but those groups are too small to overcome the US prior
for most users.

## Chronological validation

| Partition | Booking propensity | Conditional country |
|---|---:|---:|
| Through 2014-04-30 | 182,810 | 68,552 |
| May 2014 tuning | 14,895 | 5,041 |
| June 2014 holdout | 15,746 | 5,221 |

Chronological validation approximates scoring future signups and exposes
temporal drift that a random split would blur. Features and vocabularies see
no future rows during selection. The second iteration uses May macro-F1 as its
objective, with maximum drops of 0.01 NDCG@5 and 0.05 accuracy versus
frequency, plus a required 0.01 macro-F1 gain. June is opened only for the
qualifying model. Final serving models are then refit on all eligible labels.

## Booking propensity

| June holdout | ROC-AUC | Avg. precision | Accuracy @ .5 | Brier | Log loss |
|---|---:|---:|---:|---:|---:|
| Booking-rate baseline | 0.500000 | 0.376731 | 0.623269 | 0.236651 | 0.666272 |
| **CatBoost** | **0.833373** | **0.747824** | **0.770037** | **0.159317** | **0.487742** |

![Booking holdout](model/booking_holdout.png)

## May conditional-country experiments

| Candidate | NDCG@5 | Accuracy | Macro-F1 | Log loss | Top-1 classes |
|---|---:|---:|---:|---:|---:|
| Country frequency | 0.866161 | 0.780797 | 0.087691 | 0.951030 | 1 |
| SGD logistic | 0.860304 | 0.773458 | 0.087265 | 1.464932 | 1 |
| Account-only CatBoost | 0.866145 | 0.780797 | 0.087691 | 0.944676 | 1 |
| Original session CatBoost | **0.866163** | **0.780797** | 0.087691 | 0.939161 | 1 |
| Balanced CatBoost (best of 2) | 0.424609 | 0.116247 | 0.033840 | 2.289653 | many |
| Candidate-country LambdaRank | 0.864226 | **0.780797** | 0.087691 | 2.198284 | 1 |
| CatBoost ordered-session text | 0.866070 | **0.780797** | 0.087691 | **0.939068** | 1 |
| PyTorch journey GRU | 0.864819 | **0.780797** | 0.087691 | 0.946736 | 1 |
| **US/non-US hierarchy** | 0.858077 | 0.760563 | **0.097859** | 1.305635 | 3 |

![May country comparison](model/experiment_ndcg.png)

Rejected-iteration reasoning:

- Full class balancing overcorrects priors and severely harms ranking.
- LambdaRank stops after one tree; candidate prior dominates its gain, so the
  engineered affinities do not change top-1 decisions.
- Text CatBoost improves probability fit slightly but still predicts only US.
- The GRU's ordered journey representation also predicts only US; added model
  capacity cannot manufacture destination intent absent from the fields.
- The hierarchy predicts US, FR, and IT and barely clears the predeclared
  macro-F1 improvement threshold. Its May-selected gate-logit bias is −2.0.

The complete machine-readable comparison is in
[`model/experiment_table.csv`](model/experiment_table.csv); LambdaRank feature
gains are in
[`model/candidate_ranker_importance.csv`](model/candidate_ranker_importance.csv).

## June conditional-country holdout

| Model | NDCG@5 | Accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Frequency | **0.875611** | **0.800038** | 0.088891 | 0.891508 |
| Original session CatBoost | 0.875528 | **0.800038** | 0.088891 | **0.884174** |
| **US/non-US hierarchy** | 0.869368 | 0.783758 | **0.101335** | 1.280861 |

The selected hierarchy predicts 5,023 US, 195 FR, and 3 IT rows. It correctly
identifies 31 of 280 FR outcomes: 11.07% recall, 15.90% precision, and 0.1305
F1. No other non-US class has positive recall. US recall falls from 100% to
97.22%. Relative to frequency, macro-F1 rises 0.01244 while accuracy falls
0.01628 and NDCG falls 0.00624, within the frozen guardrails. Log loss worsens
0.38912, showing that calibration needs separate work.

![Country holdout](model/holdout_comparison.png)

![Country confusion matrix](model/confusion_matrix.png)

![Country recall](model/per_class_recall.png)

## Artifacts, test data, and assumptions

Model version `0032b59c0b19` contains a booking CatBoost, a country US gate, a
nine-country non-US expert, and a compressed target-free feature lookup. The
final lookup produces 204,598 US, 8,847 FR, and 6 IT top-1 predictions across
all 213,451 known IDs. These are refit-model outputs, not holdout metrics.

The “test” evidence in this repository is the June chronological slice of the
labeled user file. It represents later account signups, not a separate hidden
competition test file. The API accepts IDs in the generated lookup; it does
not accept arbitrary raw profiles.

Session events lack timestamps, so the pipeline cannot prove that each action
occurred before booking. Other next steps are searched-listing geography,
pre-booking event windows, calibrated mixture probabilities, class-aware
ranking, external future cohorts, minority-class drift monitoring, and a
fairness/product-necessity review of sensitive attributes.
