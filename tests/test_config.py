"""Unit tests for OmegaConf + Pydantic configuration management."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from beijing_pm25.config import AppConfig, load_config


def test_load_default_yaml_config() -> None:
    """Default configs/config.yaml must parse and validate into AppConfig."""
    cfg = load_config()
    assert isinstance(cfg, AppConfig)
    assert cfg.random_state == 42
    assert cfg.splits.lookback_hours == 24
    assert cfg.splits.horizon_hours == 1
    assert cfg.splits.multi_horizon_hours == 6
    assert cfg.models.hist_gradient_boosting.loss == "absolute_error"
    assert cfg.mlflow.tracking_uri == "sqlite:///mlflow.db"


def test_h6_paths_are_isolated_from_h1_artifacts() -> None:
    """Multi-horizon (H=6) output paths must reside under artifacts/h6/ without colliding with H=1."""
    cfg = load_config()
    assert cfg.paths.h6_artifacts_dir == Path("artifacts/h6")
    assert cfg.paths.h6_models_dir == Path("artifacts/h6/models")
    assert cfg.paths.h6_reports_dir == Path("artifacts/h6/reports")
    assert cfg.paths.h6_models_dir != cfg.paths.models_dir
    assert cfg.paths.h6_leaderboard_csv != cfg.paths.leaderboard_csv
    assert cfg.paths.h6_test_predictions_parquet != cfg.paths.test_predictions_parquet
    assert cfg.paths.h6_timesfm_val_cache != cfg.paths.timesfm_val_cache
    assert cfg.paths.h6_timesfm_test_cache != cfg.paths.timesfm_test_cache
    assert cfg.paths.h6_timesfm_cov_val_cache != cfg.paths.timesfm_cov_val_cache
    assert cfg.paths.h6_timesfm_cov_test_cache != cfg.paths.timesfm_cov_test_cache


def test_cli_dotlist_override() -> None:
    """OmegaConf CLI dotlist overrides must merge cleanly before Pydantic validation."""
    cfg = load_config(
        cli_overrides=[
            "models.ridge.alpha=2.5",
            "splits.lookback_hours=12",
            "splits.multi_horizon_hours=12",
        ]
    )
    assert cfg.models.ridge.alpha == 2.5
    assert cfg.splits.lookback_hours == 12
    assert cfg.splits.multi_horizon_hours == 12


def test_pydantic_rejects_invalid_values_and_unknown_keys() -> None:
    """Pydantic schema must reject negative alpha, invalid multi-horizon, and unknown keys."""
    with pytest.raises(ValidationError):
        load_config(cli_overrides=["models.ridge.alpha=-0.5"])

    with pytest.raises(ValidationError):
        load_config(cli_overrides=["splits.multi_horizon_hours=1"])

    with pytest.raises(ValidationError):
        load_config(cli_overrides=["unknown_field=123"])


def test_missing_custom_config_raises_file_not_found(tmp_path: Path) -> None:
    """Passing an explicit nonexistent config file path must raise FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config(config_path=tmp_path / "does_not_exist.yaml")
