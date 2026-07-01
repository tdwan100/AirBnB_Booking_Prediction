# First Airbnb Booking Country — Model Report

## Objective and data

The service answers two separate questions: **will this user book?** and,
**conditional on booking, which named country is most likely?** `NDF` is used
only as the negative booking outcome; `NDF` and `other` are excluded from the
country classifier and can never be returned as `predicted_country`.

The data contains 213,451 users and 10.57M session events. EDA found `NDF` at
58.35%, `US` at 79.14% of named-country bookings, age missing for 41.22% of
users, temporal drift, and session coverage for only 34.58% of users.
`date_first_booking` was excluded because its missingness perfectly reveals
`NDF`.

## Approach and validation

Validation follows account-creation time: training through April 2014, model
selection on May, and one final June holdout. The booking partitions contain
182,810/14,895/15,746 users; after excluding `NDF` and `other`, country
partitions contain 68,552/5,041/5,221 users. All categorical vocabularies,
affinities, and sequence representations are fit without future data.

Account features include cleaned age, quality flags, normalized categoricals,
calendar fields, and activity lag. Session features include 118 bounded
counts, duration statistics, device/action distributions, and missing-session
signals. Further experiments reconstruct ordered action journeys, create
TF-IDF bigrams, 32 SVD components and 24 journey clusters, learn smoothed
language/channel/device-to-country affinities, and compare candidate-country
LambdaRank, CatBoost text, a PyTorch GRU, and a hierarchical US/non-US
CatBoost with a non-US expert.

The original NDCG-selected CatBoost predicted `US` for every row. To address
the product requirement for destination discrimination, the second iteration
selected on May macro-F1 with fixed guardrails: NDCG@5 may fall by at most
0.01, accuracy by at most 0.05, and macro-F1 must improve by at least 0.01.
Only the hierarchy qualified; its gate bias was frozen before June.

## Observed June performance

| Conditional country | NDCG@5 | Accuracy | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Frequency baseline | **0.875611** | **0.800038** | 0.088891 | **0.891508** |
| Original session CatBoost | 0.875528 | **0.800038** | 0.088891 | 0.884174 |
| **Hierarchical CatBoost** | 0.869368 | 0.783758 | **0.101335** | 1.280861 |

The hierarchy predicts 5,023 US, 195 FR, and 3 IT rows instead of 5,221 US
rows. It recovers 11.1% of French destinations and raises macro-F1 by 0.01244,
but loses 1.63 accuracy points, 0.00624 NDCG, and substantial calibration.
This is a bounded discrimination improvement, not a solved multiclass problem.
The separate booking model remains strong: June ROC-AUC 0.833373, average
precision 0.747824, and log loss 0.487742.

## Run and next steps

Install with `python -m pip install -r requirements.txt`, run
`python -m airbnb_country.api`, and open `http://127.0.0.1:8000`. The committed
artifact serves model `0032b59c0b19` for IDs in its target-free feature lookup.

Next work should prioritize timestamped pre-booking events, explicit listing
geography/search intent, calibrated hierarchical probabilities, stronger
minority-country objectives, future-cohort validation, drift monitoring, and
a fairness/product-necessity review. Full experiments, rejected approaches,
plots, and reproduction commands are in the
[technical appendix](reports/APPENDIX.md).
