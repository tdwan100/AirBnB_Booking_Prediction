# First Airbnb Booking Country — Model Report

## Objective and contract

At **account signup**, the service returns a named first-booking country over a
**365-day horizon**, conditional on the user booking, plus booking propensity.
It never returns `NDF` as a country. A direct 12-class model (ten countries,
`NDF`, `other`) remains the primary offline benchmark so complete-funnel
performance is measured honestly. All models use 24 account, signup,
affiliate, device, browser, age, and calendar features. Booking date, labels,
IDs, and untimestamped sessions are excluded.

## Development and validation

EDA found 213,451 users, 58.35% `NDF`, US at 79.14% of named outcomes, 41.22%
missing age, and session instrumentation changing from 0% before 2014 to
93–99% afterward. Twenty-nine impossible booking-before-signup labels are
excluded from fitting/evaluation.

Four expanding folds validate February–May 2014; June (15,746 users) is opened
after architecture, iterations, scalar temperature calibration, and the
argmax decision rule are frozen. Depth-6 CatBoost beat depth 8 on rolling log
loss (1.00522 vs. 1.01028). Across seeds 17/42/97, rolling log-loss standard
deviation is 0.000481. Three hundred bootstrap samples quantify final
uncertainty. No class costs, balancing, or post-hoc country bias is applied.

## June results

| Primary 12-class outcome | Accuracy | NDCG@5 | Macro-F1 | Log loss |
|---|---:|---:|---:|---:|
| Frequency | 0.623269 | 0.825444 | 0.063993 | 1.100070 |
| **Signup CatBoost** | **0.661057** | **0.839368** | **0.106862** | **1.008262** |

Accuracy's 95% bootstrap interval is 0.6535–0.6688. The model materially beats
frequency but top-1 predictions remain limited to `NDF` and `US`.

The secondary booking model is useful: ROC-AUC 0.760674
(95% CI 0.7531–0.7683), average precision 0.620283, log loss 0.558923, and
top-decile lift 1.820. The conditional country CatBoost does **not** beat
frequency probability quality (0.901198 vs. 0.891509 log loss) and both choose
US for every top-1 row; it is retained as the business-facing ranking without
the previous manual US/non-US bias.

Language is a regularized categorical input, not a location rule. French
language raises the pre-June FR rate from 6.4% to 18.4%, but US remains 67.2%;
Spanish raises ES from 2.8% to 8.4%, but US remains 73.0%. Manual language
weights would overstate this signal. Rolling ablation retains language: removing
it worsens log loss for all three tasks. Removing browser also worsens both
destination tasks; its tiny booking-only gain is temporally inconsistent.

## Run and next steps

Install with `python -m pip install -r requirements.txt`, run
`python -m airbnb_country.api`, and open `http://127.0.0.1:8000`. Model
`04fa3e091a6d` serves known IDs from a target-free signup-feature lookup.
Training accepts `--task-type auto|CPU|GPU`; auto detected and successfully
tested the local RTX 4070. The committed reviewed artifact used CPU.

The next priority is timestamped pre-booking destination intent—searched
listing geography, filters, coordinates, and message/listing location—not
additional model complexity. Production also needs a genuinely external
future cohort, feature refresh for new IDs, business-cost thresholds, drift
monitoring, and fairness review. Details are in the
[technical appendix](reports/APPENDIX.md).
