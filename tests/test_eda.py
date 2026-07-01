import json
from pathlib import Path

from airbnb_country.eda import run_eda

FIXTURES = Path(__file__).parent / "fixtures"


def test_eda_writes_structured_outputs(tmp_path: Path) -> None:
    summary = run_eda(
        FIXTURES / "users.csv",
        FIXTURES / "sessions.csv",
        tmp_path,
    )

    persisted = json.loads((tmp_path / "eda_summary.json").read_text(encoding="utf-8"))
    assert summary["users"]["rows"] == 8
    assert summary["sessions"]["events"] == 10
    assert summary["sessions"]["matched_labeled_users"] == 6
    assert persisted["users"]["target_distribution"]["NDF"] == 3
    assert (tmp_path / "target_distribution.csv").is_file()
    assert (tmp_path / "language_destination_rates.csv").is_file()
    assert (tmp_path / "session_target_distribution.csv").is_file()
    assert (tmp_path / "figures" / "target_distribution.png").stat().st_size > 0
    assert (tmp_path / "figures" / "session_coverage.png").stat().st_size > 0
