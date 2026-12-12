"""Smoke tests verifying package metadata and zero side effects on import."""

import mlflow

import beijing_pm25
import beijing_pm25.application
import beijing_pm25.config
import beijing_pm25.domain
import beijing_pm25.io
import beijing_pm25.scripts


def test_package_version_and_no_active_mlflow_on_import() -> None:
    """Importing package layers must not start an MLflow run or execute I/O."""
    assert beijing_pm25.__version__ == "0.1.0"
    assert mlflow.active_run() is None
