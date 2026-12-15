"""Pure domain layer for Beijing PM2.5 forecasting (deterministic & I/O-free)."""

from beijing_pm25.domain.features import (
    SupervisedWindowPackage,
    TimesFMRollingQueries,
    build_full_cleaned_dataset,
    build_hourly_preprocessor,
    build_supervised_windows,
    build_timesfm_causal_panel,
    build_train_clean_mask,
    clean_raw_sensor_frame,
    engineer_deterministic_features,
    impute_pm25_causally,
    inverse_log_pm25,
    inverse_pm25,
    make_tabular_feature_names,
    prepare_timesfm_rolling_queries,
    split_chronologically,
)
from beijing_pm25.domain.metrics import (
    RangeDiagnosis,
    compute_forecast_metrics,
    diagnose_date_range,
    evaluate_epa_air_quality_alerts,
    normalize_test_date_bounds,
)
from beijing_pm25.domain.models import (
    build_candidate_pipelines,
    classify_epa_category,
    is_unhealthy_alert,
    make_tabular_model_pipeline,
)

__all__ = [
    "RangeDiagnosis",
    "SupervisedWindowPackage",
    "TimesFMRollingQueries",
    "build_candidate_pipelines",
    "build_full_cleaned_dataset",
    "build_hourly_preprocessor",
    "build_supervised_windows",
    "build_timesfm_causal_panel",
    "build_train_clean_mask",
    "classify_epa_category",
    "clean_raw_sensor_frame",
    "compute_forecast_metrics",
    "diagnose_date_range",
    "engineer_deterministic_features",
    "evaluate_epa_air_quality_alerts",
    "impute_pm25_causally",
    "inverse_log_pm25",
    "inverse_pm25",
    "is_unhealthy_alert",
    "make_tabular_feature_names",
    "make_tabular_model_pipeline",
    "normalize_test_date_bounds",
    "prepare_timesfm_rolling_queries",
    "split_chronologically",
]
