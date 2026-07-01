from pathlib import Path

from airbnb_country.feature_audit import (
    export_feature_importance,
    run_feature_ablation,
)

FIXTURES = Path(__file__).parent / "fixtures"


def test_feature_audit_writes_ablation_and_importance(
    artifact_dir: Path,
    tmp_path: Path,
) -> None:
    ablation = run_feature_ablation(
        FIXTURES / "users.csv",
        tmp_path,
        task_type="CPU",
        max_iterations=3,
    )
    importance = export_feature_importance(artifact_dir, tmp_path)

    assert len(ablation) == 12
    assert set(ablation["feature_scope"]) == {
        "full",
        "no_language",
        "no_browser",
        "no_language_or_browser",
    }
    assert set(ablation["task_type"]) == {"CPU"}
    assert set(importance["task"]) == {
        "primary_outcome",
        "booking",
        "conditional_country",
    }
    assert (tmp_path / "feature_ablation.csv").is_file()
    assert (tmp_path / "feature_importance.csv").is_file()
