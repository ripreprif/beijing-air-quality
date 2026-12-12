"""Integration tests for I/O repositories, MLflow tracking, and inference services."""

from pathlib import Path

import pandas as pd

from beijing_pm25.application.inference_service import EarlyWarningInferenceService
from beijing_pm25.config import MLflowConfig, load_config
from beijing_pm25.io.repositories import ArtifactRepository
from beijing_pm25.io.tracking import MLflowTrackingService


def test_artifact_repository_roundtrip(tmp_path: Path) -> None:
    """ArtifactRepository must cleanly roundtrip CSV, Parquet, and Joblib bundles."""
    repo = ArtifactRepository(tmp_path)
    df = pd.DataFrame({"val": [1.5, 2.5]}, index=["a", "b"])

    csv_path = repo.save_csv(df, tmp_path / "test.csv")
    loaded_csv = repo.load_csv(csv_path)
    assert float(loaded_csv.loc["a", "val"]) == 1.5

    pq_path = repo.save_parquet(df, tmp_path / "test.parquet")
    loaded_pq = repo.load_parquet(pq_path)
    assert float(loaded_pq.loc["b", "val"]) == 2.5

    bundle_path = repo.save_bundle({"best_sklearn_name": "HistGradientBoosting"}, tmp_path / "b.joblib")
    loaded_bundle = repo.load_bundle(bundle_path)
    assert loaded_bundle["best_sklearn_name"] == "HistGradientBoosting"


def test_mlflow_tracking_service_sqlite_lifecycle(tmp_path: Path) -> None:
    """MLflowTrackingService must connect to a local SQLite DB only after start()."""
    db_uri = f"sqlite:///{(tmp_path / 'test_mlflow.db').as_posix()}"
    svc = MLflowTrackingService(
        MLflowConfig(
            enabled=True,
            tracking_uri=db_uri,
            registry_uri=db_uri,
            experiment_name="pytest-exp",
            autolog=False,
        )
    )
    assert not svc.is_active
    svc.start()
    assert svc.is_active
    svc.log_model_run(
        run_name="smoke_run",
        params={"alpha": 0.1},
        val_metrics={"MAE (µg/m3)": 12.5},
        test_metrics={"MAE (µg/m3)": 11.3},
        train_seconds=0.5,
        infer_test_seconds=0.05,
    )
    svc.stop()
    assert not svc.is_active


def test_inference_service_parity_with_notebook_artifacts() -> None:
    """EarlyWarningInferenceService must match persisted 2014 Test predictions & warnings."""
    cfg = load_config()
    service = EarlyWarningInferenceService(cfg)

    board = service.load_leaderboard()
    assert "HistGradientBoosting" in board.index
    assert "TimesFM v3.0 (Zero-Shot)" in board.index

    res = service.inspect_test_date_range("2014-02-19", "2014-02-28")
    assert res.diagnosis.mae_winner == "TimesFM v3.0 (Zero-Shot)"
    assert res.diagnosis.observed_hours == 238

    pred = service.predict_at_test_timestamp("2014-02-25 00:00:00")
    assert pred.model_used == "HistGradientBoosting"
    assert pred.actual_pm25_ugm3 == 371.0
    assert pred.issue_public_warning is True
    assert pred.epa_category == "6. Berbahaya"
