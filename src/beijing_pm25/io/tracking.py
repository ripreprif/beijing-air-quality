"""Configurable SQL-backed MLflow tracking service with explicit lifecycle management."""

import os
from typing import Any

import mlflow

from beijing_pm25.config import MLflowConfig


class MLflowTrackingService:
    """Encapsulates MLflow experiment tracking behind explicit ``start``/``stop`` methods.

    Defaults to a local SQLite SQLAlchemy backend (``sqlite:///mlflow.db``) rather than
    the deprecated file store, and never triggers side effects at import time.
    """

    def __init__(self, config: MLflowConfig | None = None) -> None:
        """Initializes the tracking service configuration without connecting to MLflow.

        Args:
            config: Validated MLflow configuration object.
        """
        self._config = config or MLflowConfig()
        self._active = False

    @property
    def is_active(self) -> bool:
        """Indicates whether the service has been started."""
        return self._active

    def start(self) -> None:
        """Configures MLflow tracking/registry URIs, experiment, and optional autologging."""
        if not self._config.enabled:
            self._active = False
            return
        os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
        mlflow.set_tracking_uri(self._config.tracking_uri)
        mlflow.set_registry_uri(self._config.registry_uri)
        mlflow.set_experiment(self._config.experiment_name)
        if self._config.autolog:
            mlflow.sklearn.autolog()
        self._active = True

    def log_model_run(
        self,
        run_name: str,
        params: dict[str, Any],
        val_metrics: dict[str, float],
        test_metrics: dict[str, float],
        train_seconds: float,
        infer_test_seconds: float,
    ) -> None:
        """Logs parameters, runtime durations, and Validation/Test metrics for a single run.

        Args:
            run_name: Human-readable MLflow run name.
            params: Hyperparameter dictionary to log.
            val_metrics: Validation evaluation metrics dictionary.
            test_metrics: Test evaluation metrics dictionary.
            train_seconds: Training wall-clock duration in seconds.
            infer_test_seconds: Test-set inference wall-clock duration in seconds.
        """
        if not self._active or not self._config.enabled:
            return
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
            mlflow.log_metric("train_seconds", round(float(train_seconds), 4))
            mlflow.log_metric("infer_test_seconds", round(float(infer_test_seconds), 4))
            for prefix, m_dict in [("val", val_metrics), ("test", test_metrics)]:
                for key, val in m_dict.items():
                    clean_key = (
                        key.replace(" (µg/m3)", "_ugm3").replace(" (%)", "_pct").replace(">", "gt").replace(" ", "_")
                    )
                    mlflow.log_metric(f"{prefix}_{clean_key}", float(val))

    def stop(self) -> None:
        """Ends any active MLflow run and marks the service inactive."""
        if self._active and mlflow.active_run() is not None:
            mlflow.end_run()
        self._active = False
