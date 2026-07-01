from pathlib import Path

from airbnb_country.modeling import TrainingConfig, run_training

FIXTURES = Path(__file__).parent / "fixtures"


def test_training_runs_selection_holdout_and_final_refit() -> None:
    result = run_training(
        FIXTURES / "users.csv",
        FIXTURES / "sessions.csv",
        TrainingConfig(
            top_k_categories=2,
            max_iterations=5,
            early_stopping_rounds=2,
            trial_limit=1,
            rolling_folds=1,
            bootstrap_samples=20,
            sensitivity_seeds=(42,),
            include_linear=False,
            include_ablations=False,
            task_type="CPU",
        ),
    )

    assert result.split_counts == {"train": 3, "tune": 2, "holdout": 3}
    assert result.destination_split_counts == {"train": 2, "tune": 1, "holdout": 2}
    assert len(result.experiments) == 2
    assert sum(experiment["selected"] for experiment in result.experiments) == 1
    assert result.selected_name
    assert 0 <= result.selected_holdout_metrics["ndcg_at_5"] <= 1
    assert 0 <= result.booking_holdout_metrics["roc_auc"] <= 1
    assert len(result.final_features.frame) == 8
    assert set(result.target_labels) == {"FR", "NDF", "US"}
    assert set(result.country_target_labels) == {"FR", "US"}
    assert result.selected_feature_scope == "account_at_signup"
    assert result.session_timestamp_available is False
    assert result.config.task_type == "CPU"
    assert result.subgroup_metrics["session_availability"]
