"""End-to-end CLI entrypoint tests for `beijing-pm25`."""

from pathlib import Path

import pandas as pd
import pytest

from beijing_pm25.scripts import main


def test_cli_leaderboard_inspect_and_predict(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI subcommands leaderboard, inspect, and predict must return exit code 0."""
    assert main(["leaderboard"]) == 0
    out_board = capsys.readouterr().out
    assert "HistGradientBoosting" in out_board

    assert main(["inspect", "--start", "2014-10-07", "--end", "2014-10-12"]) == 0
    out_inspect = capsys.readouterr().out
    assert "DIAGNOSIS RENTANG UJI" in out_inspect

    assert main(["predict", "--timestamp", "2014-02-25 00:00:00"]) == 0
    out_pred = capsys.readouterr().out
    assert "6. Berbahaya" in out_pred


def test_cli_export_clean_csv(tmp_path: Path) -> None:
    """CLI export-clean must write a 43,800-row CSV with zero NaN values."""
    out_csv = tmp_path / "cleaned_test.csv"
    assert main(["export-clean", "--output", str(out_csv)]) == 0
    assert out_csv.exists()
    df = pd.read_csv(out_csv)
    assert len(df) == 43800
    assert int(df.isna().sum().sum()) == 0
    assert "datetime" in df.columns
    assert "wind_speed" in df.columns
    assert "split" in df.columns
