"""Configuration schemas and OmegaConf loader for Beijing PM2.5 MLOps package.

Decouples runtime settings from source code using OmegaConf for YAML/CLI dotlist
parsing and Pydantic v2 models for strict schema validation.
"""

from pathlib import Path
from typing import Literal

from omegaconf import OmegaConf
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_CONFIG_PATH = Path("configs/config.yaml")


class PathsConfig(BaseModel):
    """Filesystem paths for input datasets, caches, and generated artifacts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    data_csv: Path = Path("PRSA_data_2010.1.1-2014.12.31.csv")
    cleaned_data_csv: Path = Path("beijing_pm25_cleaned.csv")
    cache_dir: Path = Path(".cache")
    artifacts_dir: Path = Path("artifacts")
    models_dir: Path = Path("artifacts/models")
    leaderboard_csv: Path = Path("artifacts/final_leaderboard_2014.csv")
    epa_metrics_csv: Path = Path("artifacts/epa_early_warning_metrics_2014.csv")
    test_predictions_parquet: Path = Path("artifacts/test_2014_all_predictions.parquet")
    best_model_bundle_joblib: Path = Path("artifacts/best_sklearn_early_warning_bundle.joblib")
    timesfm_val_cache: Path = Path("artifacts/timesfm3_univariate_ctx512_val2013.parquet")
    timesfm_test_cache: Path = Path("artifacts/timesfm3_univariate_ctx512_test2014.parquet")
    timesfm_cov_val_cache: Path = Path("artifacts/timesfm3_covariates_best_val2013.parquet")
    timesfm_cov_test_cache: Path = Path("artifacts/timesfm3_covariates_best_test2014.parquet")
    h6_artifacts_dir: Path = Path("artifacts/h6")
    h6_models_dir: Path = Path("artifacts/h6/models")
    h6_reports_dir: Path = Path("artifacts/h6/reports")
    h6_leaderboard_csv: Path = Path("artifacts/h6/reports/leaderboard_h6_aggregate_2014.csv")
    h6_per_horizon_metrics_csv: Path = Path("artifacts/h6/reports/per_horizon_metrics_2014.csv")
    h6_per_horizon_metrics_json: Path = Path("artifacts/h6/reports/per_horizon_metrics_2014.json")
    h6_epa_metrics_csv: Path = Path("artifacts/h6/reports/epa_early_warning_h6_2014.csv")
    h6_test_predictions_parquet: Path = Path("artifacts/h6/reports/test_2014_all_predictions_h6.parquet")
    h6_timesfm_val_cache: Path = Path("artifacts/h6/timesfm3_univariate_ctx512_h6_val2013.parquet")
    h6_timesfm_test_cache: Path = Path("artifacts/h6/timesfm3_univariate_ctx512_h6_test2014.parquet")
    h6_timesfm_cov_val_cache: Path = Path("artifacts/h6/timesfm3_covariates_causal_ctx512_h6_val2013.parquet")
    h6_timesfm_cov_test_cache: Path = Path("artifacts/h6/timesfm3_covariates_causal_ctx512_h6_test2014.parquet")


class SplitConfig(BaseModel):
    """Chronological split boundaries and sliding-window dimensions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    active_start_dt: str = "2010-01-02 00:00:00"
    train_end_dt: str = "2012-12-31 23:00:00"
    val_start_dt: str = "2013-01-01 00:00:00"
    val_end_dt: str = "2013-12-31 23:00:00"
    test_start_dt: str = "2014-01-01 00:00:00"
    test_end_dt: str = "2014-12-31 23:00:00"
    lookback_hours: int = Field(default=24, ge=1)
    horizon_hours: int = Field(default=1, ge=1)
    multi_horizon_hours: int = Field(default=6, ge=2)
    max_allowed_train_gap: int = Field(default=24, ge=0)
    ts_cv_splits: int = Field(default=5, ge=2)


class EpaConfig(BaseModel):
    """EPA air quality thresholds, bins, and human-readable category labels."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    unhealthy_threshold: float = Field(default=150.0, gt=0.0)
    hazardous_threshold: float = Field(default=300.0, gt=0.0)
    regime_low_max: float = Field(default=100.0, gt=0.0)
    regime_high_max: float = Field(default=250.0, gt=0.0)
    bins: list[float] = Field(default_factory=lambda: [-1.0e9, 9.0, 35.4, 55.4, 125.4, 225.4, 1.0e9])
    labels: list[str] = Field(
        default_factory=lambda: [
            "1. Baik",
            "2. Sedang",
            "3. Tidak Sehat (Sensitif)",
            "4. Tidak Sehat",
            "5. Sangat Tidak Sehat",
            "6. Berbahaya",
        ]
    )


class FeaturesConfig(BaseModel):
    """Feature schema definitions enforcing the Serving Feature Boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    target_col: str = "pm2.5"
    raw_time_cols: list[str] = Field(default_factory=lambda: ["year", "month", "day", "hour"])
    drop_id_cols: list[str] = Field(default_factory=lambda: ["No"])
    cbwd_categories: list[str] = Field(default_factory=lambda: ["NE", "NW", "SE", "cv"])
    numeric_base_cols: list[str] = Field(
        default_factory=lambda: [
            "pm2.5",
            "DEWP",
            "TEMP",
            "PRES",
            "temp_dewp_spread",
            "wind_speed",
            "Iws_log",
            "Is",
            "Ir",
            "is_snow",
            "is_rain",
            "hour_sin",
            "hour_cos",
            "month_sin",
            "month_cos",
        ]
    )
    categorical_base_cols: list[str] = Field(default_factory=lambda: ["cbwd"])
    timesfm_past_only_cov_cols: list[str] = Field(
        default_factory=lambda: [
            "DEWP",
            "TEMP",
            "PRES",
            "temp_dewp_spread",
            "wind_speed",
            "Iws_log",
            "is_snow",
            "is_rain",
            "cbwd_NE",
            "cbwd_NW",
            "cbwd_SE",
            "cbwd_cv",
        ]
    )
    timesfm_past_future_cov_cols: list[str] = Field(
        default_factory=lambda: ["hour_sin", "hour_cos", "month_sin", "month_cos"]
    )


class RidgeParams(BaseModel):
    """Hyperparameters for Ridge Regression."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alpha: float = Field(default=0.1, gt=0.0)


class DecisionTreeParams(BaseModel):
    """Hyperparameters for DecisionTreeRegressor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_depth: int = Field(default=6, ge=1)
    min_samples_leaf: int = Field(default=50, ge=1)


class RandomForestParams(BaseModel):
    """Hyperparameters for RandomForestRegressor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    n_estimators: int = Field(default=200, ge=10)
    max_depth: int | None = Field(default=20)
    min_samples_leaf: int = Field(default=5, ge=1)
    max_features: float | Literal["sqrt", "log2"] = 0.5
    n_jobs: int = -1


class HistGradientBoostingParams(BaseModel):
    """Hyperparameters for HistGradientBoostingRegressor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    loss: Literal["squared_error", "absolute_error", "poisson", "quantile"] = "absolute_error"
    learning_rate: float = Field(default=0.05, gt=0.0)
    max_iter: int = Field(default=600, ge=10)
    max_leaf_nodes: int = Field(default=31, ge=2)
    min_samples_leaf: int = Field(default=20, ge=1)
    l2_regularization: float = Field(default=5.0, ge=0.0)
    early_stopping: bool = True


class TimesFMConfig(BaseModel):
    """Inference settings for Google Research TimesFM v3.0."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = "google/timesfm-3.0-pytorch"
    context_len: int = Field(default=512, ge=32)
    batch_size: int = Field(default=128, ge=1)
    use_gpu: bool = False
    local_files_only: bool = True


class ModelsConfig(BaseModel):
    """Grouped model hyperparameters and foundation model settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ridge: RidgeParams = Field(default_factory=RidgeParams)
    decision_tree: DecisionTreeParams = Field(default_factory=DecisionTreeParams)
    random_forest: RandomForestParams = Field(default_factory=RandomForestParams)
    hist_gradient_boosting: HistGradientBoostingParams = Field(default_factory=HistGradientBoostingParams)
    timesfm: TimesFMConfig = Field(default_factory=TimesFMConfig)


class MLflowConfig(BaseModel):
    """SQL-backed MLflow tracking and registry settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = True
    tracking_uri: str = "sqlite:///mlflow.db"
    registry_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "beijing-pm25-forecasting"
    autolog: bool = False


class AppConfig(BaseModel):
    """Top-level validated application configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    random_state: int = 42
    paths: PathsConfig = Field(default_factory=PathsConfig)
    splits: SplitConfig = Field(default_factory=SplitConfig)
    epa: EpaConfig = Field(default_factory=EpaConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)


def load_config(
    config_path: Path | str | None = DEFAULT_CONFIG_PATH,
    cli_overrides: list[str] | None = None,
) -> AppConfig:
    """Loads YAML configuration via OmegaConf, merges CLI overrides, and validates via Pydantic.

    Args:
        config_path: Path to the YAML configuration file. If None or missing when
            using defaults, falls back to built-in Pydantic defaults.
        cli_overrides: Optional list of dotlist overrides (e.g., ``["models.ridge.alpha=1.0"]``).

    Returns:
        A strictly validated, immutable ``AppConfig`` instance.
    """
    base_conf = OmegaConf.create({})
    if config_path is not None:
        resolved_path = Path(config_path)
        if resolved_path.exists():
            base_conf = OmegaConf.load(resolved_path)
        elif resolved_path != DEFAULT_CONFIG_PATH:
            raise FileNotFoundError(f"Configuration file not found: {resolved_path}")

    override_conf = OmegaConf.from_dotlist(cli_overrides or [])
    merged = OmegaConf.merge(base_conf, override_conf)
    raw_container = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    if not isinstance(raw_container, dict):
        raise TypeError("Merged OmegaConf configuration must resolve to a mapping.")
    return AppConfig.model_validate(raw_container)
