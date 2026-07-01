from pathlib import Path

import pandas as pd

from airbnb_country.reporting import generate_report_assets


def test_reporting_generates_tables_and_plots(artifact_dir: Path, tmp_path: Path) -> None:
    generate_report_assets(artifact_dir / "metrics.json", tmp_path)

    experiments = pd.read_csv(tmp_path / "experiment_table.csv")
    holdout = pd.read_csv(tmp_path / "holdout_table.csv")
    assert {"model", "ndcg_at_5", "top_1_accuracy", "selected"} <= set(experiments)
    assert len(holdout) >= 2
    assert (tmp_path / "experiment_ndcg.png").stat().st_size > 0
    assert (tmp_path / "holdout_comparison.png").stat().st_size > 0
    assert (tmp_path / "confusion_matrix.png").stat().st_size > 0
    assert (tmp_path / "per_class_recall.png").stat().st_size > 0
    assert (tmp_path / "booking_holdout.csv").is_file()
    assert (tmp_path / "booking_holdout.png").stat().st_size > 0
    assert (tmp_path / "calibration.png").stat().st_size > 0
    assert (tmp_path / "confidence_intervals.csv").is_file()
    assert (tmp_path / "conditional_country_holdout.csv").is_file()
    assert (tmp_path / "subgroup_metrics.csv").is_file()
