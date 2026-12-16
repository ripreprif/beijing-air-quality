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
from beijing_pm25.domain.features import (
    build_timesfm_causal_panel,
    engineer_deterministic_features,
    extract_timesfm_h6_arrays,
    prepare_timesfm_rolling_queries,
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
            h6_leaderboard_csv=h6_reports_dir / "leaderboard_h6_aggregate_2014.csv",
            h6_per_horizon_metrics_csv=h6_reports_dir / "per_horizon_metrics_2014.csv",
            h6_per_horizon_metrics_json=h6_reports_dir / "per_horizon_metrics_2014.json",
            h6_epa_metrics_csv=h6_reports_dir / "epa_early_warning_h6_2014.csv",
            h6_test_predictions_parquet=h6_reports_dir / "test_2014_all_predictions_h6.parquet",
            h6_timesfm_val_cache=tmp_path / "artifacts" / "h6" / "missing_uni_val.parquet",
            h6_timesfm_test_cache=tmp_path / "artifacts" / "h6" / "missing_uni_test.parquet",
            h6_timesfm_cov_val_cache=tmp_path / "artifacts" / "h6" / "missing_cov_val.parquet",
            h6_timesfm_cov_test_cache=tmp_path / "artifacts" / "h6" / "missing_cov_test.parquet",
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


def test_prepare_timesfm_rolling_queries_h6_strict_causal_covariates() -> None:
    """TimesFM H=6 queries must trim 5 tail hours, keep past_only=(12, ctx) and past_future=(4, ctx+6)."""
    dts = pd.date_range("2012-12-20 00:00:00", periods=600, freq="h")
    n = len(dts)
    base = pd.DataFrame(
        {
            "pm2.5": np.linspace(10.0, 200.0, n, dtype=np.float32),
            "DEWP": np.full(n, -4.0),
            "TEMP": np.full(n, 3.0),
            "PRES": np.full(n, 1015.0),
            "cbwd": [["NE", "NW", "SE", "cv"][i % 4] for i in range(n)],
            "Iws": np.full(n, 6.0),
            "Is": np.zeros(n, dtype=float),
            "Ir": np.zeros(n, dtype=float),
            "is_observed": np.ones(n, dtype=bool),
            "gap_length": np.zeros(n, dtype=np.int32),
        },
        index=dts,
    )
    panel = build_timesfm_causal_panel(engineer_deterministic_features(base))

    # Split covers last 48 hours of the panel; with horizon=6, last 5 hours must be trimmed -> 43 queries
    split_start = str(dts[-48])
    split_end = str(dts[-1])
    q_uni = prepare_timesfm_rolling_queries(
        panel, split_start, split_end, context_len=512, horizon=6, include_covariates=False
    )
    assert len(q_uni.contexts) == 43
    assert q_uni.contexts[0].shape == (512,)
    assert q_uni.past_only_covariates is None
    assert q_uni.past_future_covariates is None
    assert q_uni.timestamps[-1] == dts[-6]

    q_cov = prepare_timesfm_rolling_queries(
        panel, split_start, split_end, context_len=512, horizon=6, include_covariates=True
    )
    assert q_cov.past_only_covariates is not None
    assert q_cov.past_future_covariates is not None
    assert len(q_cov.past_only_covariates) == 43
    assert q_cov.past_only_covariates[0].shape == (12, 512)
    assert q_cov.past_future_covariates[0].shape == (4, 518)
    assert q_cov.past_future_covariates[-1].shape == (4, 518)


def test_extract_timesfm_h6_arrays_validates_schema_and_alignment() -> None:
    """extract_timesfm_h6_arrays must validate (N, 6) point/quantile matrices, alignment, and NaNs."""
    ts = pd.date_range("2014-01-01 00:00:00", periods=10, freq="h")
    cols: dict[str, np.ndarray] = {}
    for step in range(1, 7):
        cols[f"y_pred_h{step}"] = np.full(10, 50.0 + step, dtype=np.float32)
        cols[f"q10_h{step}"] = np.full(10, 30.0 + step, dtype=np.float32)
        cols[f"q50_h{step}"] = np.full(10, 50.0 + step, dtype=np.float32)
        cols[f"q90_h{step}"] = np.full(10, 80.0 + step, dtype=np.float32)
    cols["inference_seconds"] = np.full(10, 123.4, dtype=np.float32)
    df = pd.DataFrame(cols, index=ts)

    arrs = extract_timesfm_h6_arrays(df, expected_timestamps=ts, horizon=6)
    assert arrs.y_pred.shape == (10, 6)
    assert arrs.q10.shape == (10, 6)
    assert arrs.q90.shape == (10, 6)
    assert arrs.q50 is not None and arrs.q50.shape == (10, 6)
    assert arrs.inference_seconds == pytest.approx(123.4, rel=1e-4)

    # NaN detection
    bad_df = df.copy()
    bad_df.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        extract_timesfm_h6_arrays(bad_df, expected_timestamps=ts, horizon=6)

    # Timestamp mismatch detection
    shifted_ts = pd.date_range("2014-01-02 00:00:00", periods=10, freq="h")
    with pytest.raises(ValueError, match="timestamps mismatch"):
        extract_timesfm_h6_arrays(df, expected_timestamps=shifted_ts, horizon=6)
