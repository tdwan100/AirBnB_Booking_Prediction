# First Airbnb Booking Country — Model Report

**Business conclusion.** The repository delivers the requested local
frontend, backend, training pipeline, and country API. Booking propensity is a
useful ranking signal, but the available signup data does not support useful
top-1 destination personalization. The country endpoint is functional and
honest about that limitation; it does not manufacture non-US predictions.

## Product and approach

At account signup, the API accepts a known `user_id` and returns:

- a calibrated probability of booking within 365 days; and
- a calibrated ranking over ten named destination countries.

The responsive frontend uses the same artifact-backed API. A target-free
feature lookup supports the assignment's ID-only request contract. The model
uses 24 account, signup, affiliate, device, browser, age, and calendar fields.
Target, booking date, ID-as-feature, and sessions are excluded. Sessions have
no event timestamp, so their availability at signup cannot be established.
Training is a rerunnable offline job; the API loads a versioned artifact rather
than retraining whenever the server starts.

Model selection uses four expanding temporal folds covering February–May
2014. Architecture, iteration count, and temperature calibration are frozen
before the 15,746-user June cohort is evaluated. Candidates include frequency
and SGD baselines plus depth-6/depth-8 CatBoost. Three seeds, 300 bootstrap
resamples, calibration, feature ablations, and subgroup audits test stability.
June is used because it is the latest account-creation month in the dataset,
not because June has special business meaning.

## June evidence

| Task and metric | Baseline | Model | Assessment |
|---|---:|---:|---|
| Direct 12-class accuracy | 0.6233 | **0.6611** | Meaningful improvement |
| Direct NDCG@5 | 0.8254 | **0.8394** | Modest improvement |
| Booking ROC-AUC | 0.5000 | **0.7607** | Useful ranking signal |
| Booking log loss | 0.6663 | **0.5589** | Better probabilities |
| Named-country accuracy | **0.8000** | **0.8000** | No improvement |
| Named-country log loss | **0.8915** | 0.9012 | Worse than frequency |

The direct model's accuracy 95% interval is 0.6535–0.6688. Booking ROC-AUC is
0.7607 (95% CI 0.7531–0.7683), with Brier score 0.1893 and calibration error
0.0158. The named-country model selects US for every June row because US is
79.14% of named outcomes and signup fields contain little destination intent.

## Run and next decision

```powershell
python -m pip install -r requirements.txt
python -m airbnb_country.api
```

Open `http://127.0.0.1:8000`; API documentation is at `/docs`. The committed
artifact serves the supplied 213,451 IDs. Unknown IDs return 404.

The next investment should be timestamped pre-booking destination intent:
search geography, listing coordinates, map viewport, filters, and message
location. Production would also require new-user feature ingestion, external
future-cohort validation, drift monitoring, and fairness review. Full evidence
and rejected approaches are in the [technical appendix](reports/APPENDIX.md).
