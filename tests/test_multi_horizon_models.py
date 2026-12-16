"""Unit and integration tests for Phase 3 multi-horizon (H=6) baselines and tabular pipelines."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor

from beijing_pm25.application.training_pipeline import TrainingOrchestrator
from beijing_pm25.config import (
    AppConfig,
    DecisionTreeParams,
    HistGradientBoostingParams,
    MLflowConfig,
    ModelsConfig,
    PathsConfig,
    RandomForestParams,
    SplitConfig,
)
from beijing_pm25.domain.models import (
    build_candidate_pipelines,
    build_naive_persistence_predictions,
)
from beijing_pm25.io.repositories import ArtifactRepository
from beijing_pm25.scripts import build_parser


def test_build_naive_persistence_predictions_1d_and_h6() -> None:
    """Naive persistence must return 1D for H=1 and tiled (N, 6) for H=6."""
    y_prev = np.array([12.5, 85.0, 210.0], dtype=np.float32)

    pred_h1 = build_naive_persistence_predictions(y_prev, horizon=1)
    assert pred_h1.shape == (3,)
    np.testing.assert_allclose(pred_h1, y_prev)

    pred_h6 = build_naive_persistence_predictions(y_prev, horizon=6)
    assert pred_h6.shape == (3, 6)
    for step in range(6):
        np.testing.assert_allclose(pred_h6[:, step], y_prev)

    with pytest.raises(ValueError, match="horizon"):
        build_naive_persistence_predictions(y_prev, horizon=0)


def test_candidate_pipelines_h1_and_h6_multioutput_fit_predict() -> None:
    """H=1 keeps raw HGB; H=6 wraps HGB in MultiOutputRegressor and all 5 models output (N, 6)."""
    light_cfg = ModelsConfig(
        decision_tree=DecisionTreeParams(max_depth=3, min_samples_leaf=5),
        random_forest=RandomForestParams(n_estimators=10, max_depth=5, min_samples_leaf=3, n_jobs=1),
        hist_gradient_boosting=HistGradientBoostingParams(
            max_iter=15, max_leaf_nodes=8, min_samples_leaf=5, early_stopping=False
        ),
    )

    pipes_h1 = build_candidate_pipelines(models_cfg=light_cfg, random_state=42, horizon=1)
    assert isinstance(pipes_h1["HistGradientBoosting"].named_steps["regressor"], HistGradientBoostingRegressor)

    pipes_h6 = build_candidate_pipelines(models_cfg=light_cfg, random_state=42, horizon=6)
    hgb_reg_h6 = pipes_h6["HistGradientBoosting"].named_steps["regressor"]
    assert isinstance(hgb_reg_h6, MultiOutputRegressor)
    assert hgb_reg_h6.n_jobs == -1
    assert isinstance(hgb_reg_h6.estimator, HistGradientBoostingRegressor)

    rng = np.random.default_rng(42)
    x_tr = pd.DataFrame(rng.uniform(0.0, 1.0, size=(80, 20)), columns=[f"f{i}" for i in range(20)])
    y_tr = rng.uniform(0.05, 0.95, size=(80, 6)).astype(np.float32)
    x_te = pd.DataFrame(rng.uniform(0.0, 1.0, size=(12, 20)), columns=[f"f{i}" for i in range(20)])

    for name, pipe in pipes_h6.items():
        with joblib.parallel_config(backend="threading"):
            pipe.fit(x_tr, y_tr)
            preds = pipe.predict(x_te)
        assert preds.shape == (12, 6), f"{name} returned shape {preds.shape}, expected (12, 6)"
        assert np.isfinite(preds).all()

    # DummyMean must predict the exact column-wise Train mean for all 6 horizons
    dummy_preds = pipes_h6["DummyMean"].predict(x_te)
    np.testing.assert_allclose(dummy_preds[0], y_tr.mean(axis=0), atol=1e-5)


def test_training_orchestrator_run_multi_horizon_persists_isolated_h6_artifacts(tmp_path: Path) -> None:
    """run_multi_horizon must log H=6 runs to SQLite MLflow and save all bundles under h6_models_dir."""
    dts = pd.date_range("2010-01-01 00:00:00", periods=24 + 96 + 48 + 48, freq="h")
    n = len(dts)
    rng = np.random.default_rng(42)
    pm25 = rng.uniform(15.0, 240.0, size=n)
    pm25[:24] = np.nan

    raw_df = pd.DataFrame(
        {
            "No": np.arange(1, n + 1),
            "year": dts.year,
            "month": dts.month,
            "day": dts.day,
            "hour": dts.hour,
            "pm2.5": pm25,
            "DEWP": rng.uniform(-10.0, 10.0, size=n),
            "TEMP": rng.uniform(10.0, 25.0, size=n),
            "PRES": rng.uniform(1005.0, 1025.0, size=n),
            "cbwd": [["NE", "NW", "SE", "cv"][i % 4] for i in range(n)],
            "Iws": np.full(n, 5.0),
            "Is": np.zeros(n, dtype=int),
            "Ir": np.zeros(n, dtype=int),
        }
    )
    csv_path = tmp_path / "synthetic_prsa.csv"
    raw_df.to_csv(csv_path, index=False)

    h6_models_dir = tmp_path / "artifacts" / "h6" / "models"
    h6_reports_dir = tmp_path / "artifacts" / "h6" / "reports"
    db_uri = f"sqlite:///{(tmp_path / 'mlflow_h6.db').as_posix()}"

    cfg = AppConfig(
        paths=PathsConfig(
            data_csv=csv_path,
            cache_dir=tmp_path / ".cache",
            artifacts_dir=tmp_path / "artifacts",
            h6_artifacts_dir=tmp_path / "artifacts" / "h6",
            h6_models_dir=h6_models_dir,
            h6_reports_dir=h6_reports_dir,
        ),
        splits=SplitConfig(
            active_start_dt=str(dts[24]),
            train_end_dt=str(dts[24 + 96 - 1]),
            val_start_dt=str(dts[24 + 96]),
            val_end_dt=str(dts[24 + 96 + 48 - 1]),
            test_start_dt=str(dts[24 + 96 + 48]),
            test_end_dt=str(dts[-1]),
            lookback_hours=24,
            horizon_hours=1,
            multi_horizon_hours=6,
            max_allowed_train_gap=24,
        ),
        models=ModelsConfig(
            decision_tree=DecisionTreeParams(max_depth=3, min_samples_leaf=4),
            random_forest=RandomForestParams(n_estimators=10, max_depth=5, min_samples_leaf=2, n_jobs=1),
            hist_gradient_boosting=HistGradientBoostingParams(
                max_iter=15, max_leaf_nodes=8, min_samples_leaf=4, early_stopping=False
            ),
        ),
        mlflow=MLflowConfig(
            enabled=True,
            tracking_uri=db_uri,
            registry_uri=db_uri,
            experiment_name="pytest-h6",
            autolog=False,
        ),
    )

    orchestrator = TrainingOrchestrator(cfg)
    board = orchestrator.run_multi_horizon(horizon=6)

    expected_models = {
        "Naive Persistence",
        "DummyMean",
        "Ridge",
        "DecisionTree",
        "RandomForest",
        "HistGradientBoosting",
    }
    assert set(board.index) == expected_models

    # Verify all persisted H=6 bundles exist strictly under h6_models_dir
    expected_files = [
        "preprocessor.joblib",
        "DummyMean.joblib",
        "Ridge.joblib",
        "DecisionTree.joblib",
        "RandomForest.joblib",
        "HistGradientBoosting.joblib",
        "best_sklearn_h6_bundle.joblib",
    ]
    repo = ArtifactRepository(h6_models_dir)
    for fname in expected_files:
        fpath = h6_models_dir / fname
        assert fpath.exists(), f"Missing expected H=6 bundle: {fpath}"
        loaded = repo.load_bundle(fpath)
        assert loaded["horizon_hours"] == 6

    pre_bundle = repo.load_bundle(h6_models_dir / "preprocessor.joblib")
    assert "hourly_preprocessor" in pre_bundle
    assert "target_scaler" in pre_bundle
    assert len(pre_bundle["tabular_feature_names"]) == 456

    # Ensure 1-hour root artifacts directory was NOT polluted with 1-hour leaderboard files
    assert not (tmp_path / "artifacts" / "final_leaderboard_2014.csv").exists()

    # Verify CLI --horizon 6 parser flag
    parsed = build_parser().parse_args(["train", "--horizon", "6", "--skip-timesfm"])
    assert parsed.horizon == 6
    assert parsed.skip_timesfm is True
