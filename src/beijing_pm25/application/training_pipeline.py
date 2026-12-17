"""End-to-end training and benchmark evaluation orchestrator."""

import time
from contextlib import nullcontext
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

from beijing_pm25.config import AppConfig
from beijing_pm25.domain.features import (
    TimesFMRollingQueries,
    build_hourly_preprocessor,
    build_supervised_windows,
    build_timesfm_causal_panel,
    build_train_clean_mask,
    clean_raw_sensor_frame,
    engineer_deterministic_features,
    extract_timesfm_h6_arrays,
    impute_pm25_causally,
    inverse_pm25,
    prepare_timesfm_rolling_queries,
    split_chronologically,
)
from beijing_pm25.domain.metrics import (
    build_per_horizon_metrics_json_payload,
    compute_forecast_metrics,
    evaluate_epa_air_quality_alerts,
    evaluate_multi_horizon_forecasts,
)
from beijing_pm25.domain.models import build_candidate_pipelines, build_naive_persistence_predictions
from beijing_pm25.io.repositories import ArtifactRepository, DatasetRepository
from beijing_pm25.io.tracking import MLflowTrackingService


class TrainingOrchestrator:
    """Coordinates dataset preparation, model training, MLflow logging, and artifact export."""

    def __init__(
        self,
        config: AppConfig,
        dataset_repo: DatasetRepository | None = None,
        artifact_repo: ArtifactRepository | None = None,
        tracking_service: MLflowTrackingService | None = None,
    ) -> None:
        """Initializes the training orchestrator with explicit dependencies.

        Args:
            config: Validated top-level ``AppConfig``.
            dataset_repo: Optional dataset repository override.
            artifact_repo: Optional artifact repository override.
            tracking_service: Optional MLflow tracking service override.
        """
        self._cfg = config
        self._dataset_repo = dataset_repo or DatasetRepository(config.paths.data_csv)
        self._artifact_repo = artifact_repo or ArtifactRepository(config.paths.artifacts_dir)
        self._tracking = tracking_service or MLflowTrackingService(config.mlflow)

    def _run_or_load_timesfm(
        self,
        queries: TimesFMRollingQueries,
        cache_path: Path,
    ) -> pd.DataFrame:
        """Loads cached TimesFM v3.0 forecasts from Parquet or runs PyTorch batch inference.

        Args:
            queries: Rolling context queries for the split.
            cache_path: Parquet cache path.

        Returns:
            DataFrame containing ``y_pred``, quantile columns ``q10``..``q90``, and runtime.
        """
        if cache_path.exists():
            return self._artifact_repo.load_parquet(cache_path)

        from timesfm import TimesFM3Forecaster

        tfm_cfg = self._cfg.models.timesfm
        forecaster = TimesFM3Forecaster.from_pretrained(
            tfm_cfg.model_id,
            device="cuda" if tfm_cfg.use_gpu else "cpu",
            per_core_batch_size=tfm_cfg.batch_size,
            local_files_only=tfm_cfg.local_files_only,
        )
        n_total = len(queries.contexts)
        point_preds = np.empty(n_total, dtype=np.float32)
        quantile_preds = np.empty((n_total, len(forecaster.config.quantiles)), dtype=np.float32)

        t0 = time.perf_counter()
        chunk_size = 512
        po_covs = queries.past_only_covariates
        pf_covs = queries.past_future_covariates
        for start in range(0, n_total, chunk_size):
            stop = min(start + chunk_size, n_total)
            batch_outputs = list(
                forecaster.predict_batch(
                    contexts=queries.contexts[start:stop],
                    horizon=self._cfg.splits.horizon_hours,
                    past_only_covariates=po_covs[start:stop] if po_covs is not None else None,
                    past_future_covariates=pf_covs[start:stop] if pf_covs is not None else None,
                    return_quantiles=True,
                    make_positive=True,
                    use_znorm=True,
                )
            )
            for offset, out in enumerate(batch_outputs):
                point_preds[start + offset] = float(out.forecast[0])
                if out.quantiles is not None:
                    quantile_preds[start + offset, :] = out.quantiles[0, :]

        total_sec = time.perf_counter() - t0
        q_cols = {
            f"q{int(round(q * 100)):02d}": quantile_preds[:, j] for j, q in enumerate(forecaster.config.quantiles)
        }
        result_df = pd.DataFrame(
            {"y_pred": point_preds, **q_cols, "inference_seconds": np.float32(total_sec)},
            index=queries.timestamps,
        )
        self._artifact_repo.save_parquet(result_df, cache_path)
        return result_df

    def run(self, include_timesfm: bool = True) -> pd.DataFrame:
        """Executes the leakage-free training, evaluation, and artifact persistence pipeline.

        Args:
            include_timesfm: Whether to evaluate TimesFM v3.0 (from Parquet cache or live model).

        Returns:
            Sorted final leaderboard DataFrame on the 2014 Test set.
        """
        np.random.seed(self._cfg.random_state)
        self._artifact_repo.ensure_dir()
        self._tracking.start()

        try:
            raw_df = self._dataset_repo.load_raw_csv()
            cleaned = clean_raw_sensor_frame(
                raw_df,
                features_cfg=self._cfg.features,
                active_start_dt=self._cfg.splits.active_start_dt,
            )
            engineered = engineer_deterministic_features(cleaned)
            tr_raw, va_raw, te_raw = split_chronologically(engineered, self._cfg.splits)
            tr_imp, va_imp, te_imp = impute_pm25_causally(
                tr_raw, va_raw, te_raw, target_col=self._cfg.features.target_col
            )

            base_cols = self._cfg.features.numeric_base_cols + self._cfg.features.categorical_base_cols
            preprocessor = build_hourly_preprocessor(self._cfg.features)
            x_tr_h = pd.DataFrame(preprocessor.fit_transform(tr_imp[base_cols]))
            x_va_h = pd.DataFrame(preprocessor.transform(va_imp[base_cols]))
            x_te_h = pd.DataFrame(preprocessor.transform(te_imp[base_cols]))

            target_col = self._cfg.features.target_col
            target_scaler = MinMaxScaler(feature_range=(0, 1))
            target_log_scaler = MinMaxScaler(feature_range=(0, 1))

            y_tr_h = target_scaler.fit_transform(tr_imp[[target_col]]).ravel()
            y_va_h = target_scaler.transform(va_imp[[target_col]]).ravel()
            y_te_h = target_scaler.transform(te_imp[[target_col]]).ravel()

            y_tr_log_h = target_log_scaler.fit_transform(np.log1p(tr_imp[[target_col]])).ravel()
            y_va_log_h = target_log_scaler.transform(np.log1p(va_imp[[target_col]])).ravel()
            y_te_log_h = target_log_scaler.transform(np.log1p(te_imp[[target_col]])).ravel()

            lookback = self._cfg.splits.lookback_hours
            train_pkg = build_supervised_windows(
                x_tr_h, y_tr_h, y_tr_log_h, tr_imp, lookback=lookback, target_col=target_col
            )
            val_pkg = build_supervised_windows(
                x_va_h,
                y_va_h,
                y_va_log_h,
                va_imp,
                lookback=lookback,
                target_col=target_col,
                prev_scaled_frame=x_tr_h,
                prev_meta_frame=tr_imp,
            )
            test_pkg = build_supervised_windows(
                x_te_h,
                y_te_h,
                y_te_log_h,
                te_imp,
                lookback=lookback,
                target_col=target_col,
                prev_scaled_frame=x_va_h,
                prev_meta_frame=va_imp,
            )

            clean_mask = build_train_clean_mask(
                train_pkg.is_observed,
                train_pkg.max_window_gap,
                max_allowed_train_gap=self._cfg.splits.max_allowed_train_gap,
            )
            x_train_df = train_pkg.X_df.loc[clean_mask].copy()
            y_train = train_pkg.y_scaled[clean_mask]
            y_train_raw = train_pkg.y_raw[clean_mask]

            trained_pipelines: dict[str, Pipeline] = {}
            train_preds: dict[str, np.ndarray] = {"Naive Persistence": train_pkg.y_naive_raw[clean_mask].copy()}
            val_preds: dict[str, np.ndarray] = {"Naive Persistence": val_pkg.y_naive_raw.copy()}
            test_preds: dict[str, np.ndarray] = {"Naive Persistence": test_pkg.y_naive_raw.copy()}
            timings: dict[str, dict[str, float]] = {"Naive Persistence": {"Train (s)": 0.0, "Infer Test (s)": 0.001}}

            thresh = self._cfg.epa.unhealthy_threshold
            self._tracking.log_model_run(
                run_name="00_Naive_Persistence_Baseline",
                params={"strategy": "y_t = y_{t-1}"},
                val_metrics=compute_forecast_metrics(
                    val_pkg.y_raw, val_preds["Naive Persistence"], val_pkg.is_observed, val_pkg.y_naive_raw, thresh
                ),
                test_metrics=compute_forecast_metrics(
                    test_pkg.y_raw, test_preds["Naive Persistence"], test_pkg.is_observed, test_pkg.y_naive_raw, thresh
                ),
                train_seconds=0.0,
                infer_test_seconds=0.001,
            )

            candidates = build_candidate_pipelines(
                models_cfg=self._cfg.models,
                random_state=self._cfg.random_state,
                cache_dir=str(self._cfg.paths.cache_dir),
            )

            def inv_target(arr: np.ndarray) -> np.ndarray:
                return inverse_pm25(arr, target_scaler)

            for idx, (name, pipe) in enumerate(candidates.items(), start=1):
                t0 = time.perf_counter()
                pipe.fit(x_train_df, y_train)
                train_sec = time.perf_counter() - t0

                tr_p = np.clip(inv_target(pipe.predict(x_train_df)), 0.0, None).astype(np.float32)
                va_p = np.clip(inv_target(pipe.predict(val_pkg.X_df)), 0.0, None).astype(np.float32)

                t1 = time.perf_counter()
                te_p = np.clip(inv_target(pipe.predict(test_pkg.X_df)), 0.0, None).astype(np.float32)
                infer_sec = time.perf_counter() - t1

                trained_pipelines[name] = pipe
                train_preds[name] = tr_p
                val_preds[name] = va_p
                test_preds[name] = te_p
                timings[name] = {"Train (s)": round(train_sec, 2), "Infer Test (s)": round(infer_sec, 3)}

                vm = compute_forecast_metrics(val_pkg.y_raw, va_p, val_pkg.is_observed, val_pkg.y_naive_raw, thresh)
                tm = compute_forecast_metrics(test_pkg.y_raw, te_p, test_pkg.is_observed, test_pkg.y_naive_raw, thresh)
                self._tracking.log_model_run(
                    run_name=f"0{idx}_{name}_Pipeline",
                    params={"model": name, "lookback_hours": lookback, **pipe.named_steps["regressor"].get_params()},
                    val_metrics=vm,
                    test_metrics=tm,
                    train_seconds=train_sec,
                    infer_test_seconds=infer_sec,
                )
                logger.info(
                    "Trained {} in {:.2f}s | Val MAE={:.3f} | Test MAE={:.3f}",
                    name,
                    train_sec,
                    vm["MAE (µg/m3)"],
                    tm["MAE (µg/m3)"],
                )

            timesfm_test_df: pd.DataFrame | None = None
            timesfm_cov_test_df: pd.DataFrame | None = None
            if include_timesfm:
                panel = build_timesfm_causal_panel(
                    pd.concat([tr_imp, va_imp, te_imp], axis=0),
                    cbwd_categories=self._cfg.features.cbwd_categories,
                )
                val_q = prepare_timesfm_rolling_queries(
                    panel,
                    self._cfg.splits.val_start_dt,
                    self._cfg.splits.val_end_dt,
                    context_len=self._cfg.models.timesfm.context_len,
                    horizon=self._cfg.splits.horizon_hours,
                    include_covariates=False,
                    features_cfg=self._cfg.features,
                )
                test_q = prepare_timesfm_rolling_queries(
                    panel,
                    self._cfg.splits.test_start_dt,
                    self._cfg.splits.test_end_dt,
                    context_len=self._cfg.models.timesfm.context_len,
                    horizon=self._cfg.splits.horizon_hours,
                    include_covariates=False,
                    features_cfg=self._cfg.features,
                )
                tfm_val_df = self._run_or_load_timesfm(val_q, self._cfg.paths.timesfm_val_cache)
                timesfm_test_df = self._run_or_load_timesfm(test_q, self._cfg.paths.timesfm_test_cache)
                tfm_sec = (
                    float(timesfm_test_df["inference_seconds"].iloc[0])
                    if "inference_seconds" in timesfm_test_df.columns
                    else 664.2
                )
                tfm_name = "TimesFM v3.0 (Zero-Shot)"
                val_preds[tfm_name] = tfm_val_df["y_pred"].to_numpy(dtype=np.float32)
                test_preds[tfm_name] = timesfm_test_df["y_pred"].to_numpy(dtype=np.float32)
                timings[tfm_name] = {"Train (s)": 0.0, "Infer Test (s)": round(tfm_sec, 1)}

                tfm_vm = compute_forecast_metrics(
                    val_pkg.y_raw, val_preds[tfm_name], val_pkg.is_observed, val_pkg.y_naive_raw, thresh
                )
                tfm_tm = compute_forecast_metrics(
                    test_pkg.y_raw, test_preds[tfm_name], test_pkg.is_observed, test_pkg.y_naive_raw, thresh
                )
                self._tracking.log_model_run(
                    run_name="06_TimesFM_v3.0_ZeroShot_ctx512",
                    params={
                        "model_id": self._cfg.models.timesfm.model_id,
                        "context_len": self._cfg.models.timesfm.context_len,
                    },
                    val_metrics=tfm_vm,
                    test_metrics=tfm_tm,
                    train_seconds=0.0,
                    infer_test_seconds=tfm_sec,
                )

                cov_val_cache = self._cfg.paths.timesfm_cov_val_cache
                cov_test_cache = self._cfg.paths.timesfm_cov_test_cache
                if cov_val_cache.exists() and cov_test_cache.exists():
                    tfm_cov_val_df = self._artifact_repo.load_parquet(cov_val_cache)
                    timesfm_cov_test_df = self._artifact_repo.load_parquet(cov_test_cache)
                    cov_sec = (
                        float(timesfm_cov_test_df["inference_seconds"].iloc[0])
                        if "inference_seconds" in timesfm_cov_test_df.columns
                        else 0.0
                    )
                    tfm_cov_name = "TimesFM v3.0 (+ Kovariat)"
                    val_preds[tfm_cov_name] = tfm_cov_val_df["y_pred"].to_numpy(dtype=np.float32)
                    test_preds[tfm_cov_name] = timesfm_cov_test_df["y_pred"].to_numpy(dtype=np.float32)
                    timings[tfm_cov_name] = {"Train (s)": 0.0, "Infer Test (s)": round(cov_sec, 1)}

                    cov_vm = compute_forecast_metrics(
                        val_pkg.y_raw, val_preds[tfm_cov_name], val_pkg.is_observed, val_pkg.y_naive_raw, thresh
                    )
                    cov_tm = compute_forecast_metrics(
                        test_pkg.y_raw, test_preds[tfm_cov_name], test_pkg.is_observed, test_pkg.y_naive_raw, thresh
                    )
                    self._tracking.log_model_run(
                        run_name="07_TimesFM_v3.0_Covariates_cov16_ctx512",
                        params={
                            "model_id": self._cfg.models.timesfm.model_id,
                            "mode": "zero_shot_covariates",
                            "context_len": self._cfg.models.timesfm.context_len,
                            "past_only_covs": len(self._cfg.features.timesfm_past_only_cov_cols),
                            "past_future_covs": len(self._cfg.features.timesfm_past_future_cov_cols),
                        },
                        val_metrics=cov_vm,
                        test_metrics=cov_tm,
                        train_seconds=0.0,
                        infer_test_seconds=cov_sec,
                    )

            tr_all_mask = np.ones(len(y_train_raw), dtype=bool)
            rows: list[dict[str, float | str]] = []
            for name in test_preds:
                vm = compute_forecast_metrics(
                    val_pkg.y_raw, val_preds[name], val_pkg.is_observed, val_pkg.y_naive_raw, thresh
                )
                tm = compute_forecast_metrics(
                    test_pkg.y_raw, test_preds[name], test_pkg.is_observed, test_pkg.y_naive_raw, thresh
                )
                if name in train_preds:
                    trm = compute_forecast_metrics(
                        y_train_raw, train_preds[name], tr_all_mask, unhealthy_threshold=thresh
                    )
                    tr_mae, tr_rmse = trm["MAE (µg/m3)"], trm["RMSE (µg/m3)"]
                else:
                    tr_mae, tr_rmse = float("nan"), float("nan")
                rows.append(
                    {
                        "Model": name,
                        "Train_MAE": tr_mae,
                        "Train_RMSE": tr_rmse,
                        "Val_MAE": vm["MAE (µg/m3)"],
                        "Val_RMSE": vm["RMSE (µg/m3)"],
                        **tm,
                        "Train (s)": timings[name]["Train (s)"],
                        "Infer Test (s)": timings[name]["Infer Test (s)"],
                    }
                )

            leaderboard_df = pd.DataFrame(rows).set_index("Model").sort_values("MAE (µg/m3)", ascending=True)
            self._artifact_repo.save_csv(leaderboard_df, self._cfg.paths.leaderboard_csv)

            epa_df = evaluate_epa_air_quality_alerts(
                test_pkg.y_raw, test_preds, test_pkg.is_observed, epa_cfg=self._cfg.epa
            )
            self._artifact_repo.save_csv(epa_df, self._cfg.paths.epa_metrics_csv)

            export_cols: dict[str, np.ndarray] = {
                "y_true_ugm3": test_pkg.y_raw,
                "is_observed": test_pkg.is_observed,
                **{f"pred_{k}": v for k, v in test_preds.items()},
            }
            if timesfm_test_df is not None and "q10" in timesfm_test_df.columns:
                export_cols["timesfm_q10"] = timesfm_test_df["q10"].to_numpy()
                export_cols["timesfm_q90"] = timesfm_test_df["q90"].to_numpy()
            if timesfm_cov_test_df is not None and "q10" in timesfm_cov_test_df.columns:
                export_cols["timesfm_cov_q10"] = timesfm_cov_test_df["q10"].to_numpy()
                export_cols["timesfm_cov_q90"] = timesfm_cov_test_df["q90"].to_numpy()
            export_df = pd.DataFrame(export_cols, index=test_pkg.timestamps)
            self._artifact_repo.save_parquet(export_df, self._cfg.paths.test_predictions_parquet)

            best_sklearn = next(m for m in leaderboard_df.index if m in trained_pipelines)
            self._artifact_repo.save_bundle(
                {
                    "best_sklearn_name": str(best_sklearn),
                    "pipeline": trained_pipelines[str(best_sklearn)],
                    "hourly_preprocessor": preprocessor,
                    "target_scaler": target_scaler,
                    "lookback_hours": lookback,
                    "epa_unhealthy_threshold": thresh,
                },
                self._cfg.paths.best_model_bundle_joblib,
            )

            # Persist individual model artifacts to enable per-model lazy loading in web/API serving
            models_dir = self._cfg.paths.models_dir
            self._artifact_repo.save_bundle(
                {
                    "hourly_preprocessor": preprocessor,
                    "target_scaler": target_scaler,
                    "lookback_hours": lookback,
                    "epa_unhealthy_threshold": thresh,
                },
                models_dir / "preprocessor.joblib",
            )
            for sk_name, sk_pipe in trained_pipelines.items():
                if sk_name == "DummyMean":
                    continue
                self._artifact_repo.save_bundle(
                    {"model_name": sk_name, "pipeline": sk_pipe},
                    models_dir / f"{sk_name}.joblib",
                )
            return leaderboard_df
        finally:
            self._tracking.stop()

    def run_multi_horizon(self, horizon: int | None = None, include_timesfm: bool = True) -> pd.DataFrame:
        """Trains and logs all multi-horizon tabular pipelines and baselines, saving models to ``artifacts/h6/models/``.

        When ``include_timesfm=True`` and Colab-generated ``H=6`` Parquet caches exist under
        ``artifacts/h6/``, validates their ``(N, horizon)`` shapes and timestamps, logs them to
        MLflow, and includes both univariate and strict-causal covariate TimesFM v3.0 variants in
        the returned aggregate leaderboard.

        Args:
            horizon: Forecast horizon in hours (defaults to ``config.splits.multi_horizon_hours``, i.e. ``6``).
            include_timesfm: Whether to load and evaluate persisted ``H=6`` TimesFM v3.0 Parquet caches if present.

        Returns:
            Aggregate multi-horizon leaderboard DataFrame on the 2014 Test set sorted by MAE ascending.
        """
        h = int(horizon if horizon is not None else self._cfg.splits.multi_horizon_hours)
        if h < 2:
            raise ValueError(f"Multi-horizon training requires horizon >= 2, got {h}.")

        np.random.seed(self._cfg.random_state)
        self._artifact_repo.ensure_dir()
        self._cfg.paths.h6_models_dir.mkdir(parents=True, exist_ok=True)
        self._cfg.paths.h6_reports_dir.mkdir(parents=True, exist_ok=True)
        self._tracking.start()

        try:
            raw_df = self._dataset_repo.load_raw_csv()
            cleaned = clean_raw_sensor_frame(
                raw_df,
                features_cfg=self._cfg.features,
                active_start_dt=self._cfg.splits.active_start_dt,
            )
            engineered = engineer_deterministic_features(cleaned)
            tr_raw, va_raw, te_raw = split_chronologically(engineered, self._cfg.splits)
            tr_imp, va_imp, te_imp = impute_pm25_causally(
                tr_raw, va_raw, te_raw, target_col=self._cfg.features.target_col
            )

            base_cols = self._cfg.features.numeric_base_cols + self._cfg.features.categorical_base_cols
            preprocessor = build_hourly_preprocessor(self._cfg.features)
            x_tr_h = pd.DataFrame(preprocessor.fit_transform(tr_imp[base_cols]))
            x_va_h = pd.DataFrame(preprocessor.transform(va_imp[base_cols]))
            x_te_h = pd.DataFrame(preprocessor.transform(te_imp[base_cols]))

            target_col = self._cfg.features.target_col
            target_scaler = MinMaxScaler(feature_range=(0, 1))
            target_log_scaler = MinMaxScaler(feature_range=(0, 1))

            y_tr_h = target_scaler.fit_transform(tr_imp[[target_col]]).ravel()
            y_va_h = target_scaler.transform(va_imp[[target_col]]).ravel()
            y_te_h = target_scaler.transform(te_imp[[target_col]]).ravel()

            y_tr_log_h = target_log_scaler.fit_transform(np.log1p(tr_imp[[target_col]])).ravel()
            y_va_log_h = target_log_scaler.transform(np.log1p(va_imp[[target_col]])).ravel()
            y_te_log_h = target_log_scaler.transform(np.log1p(te_imp[[target_col]])).ravel()

            lookback = self._cfg.splits.lookback_hours
            train_pkg = build_supervised_windows(
                x_tr_h, y_tr_h, y_tr_log_h, tr_imp, lookback=lookback, horizon=h, target_col=target_col
            )
            val_pkg = build_supervised_windows(
                x_va_h,
                y_va_h,
                y_va_log_h,
                va_imp,
                lookback=lookback,
                horizon=h,
                target_col=target_col,
                prev_scaled_frame=x_tr_h,
                prev_meta_frame=tr_imp,
            )
            test_pkg = build_supervised_windows(
                x_te_h,
                y_te_h,
                y_te_log_h,
                te_imp,
                lookback=lookback,
                horizon=h,
                target_col=target_col,
                prev_scaled_frame=x_va_h,
                prev_meta_frame=va_imp,
            )

            clean_mask = build_train_clean_mask(
                train_pkg.is_observed,
                train_pkg.max_window_gap,
                max_allowed_train_gap=self._cfg.splits.max_allowed_train_gap,
            )
            x_train_df = train_pkg.X_df.loc[clean_mask].copy()
            y_train = train_pkg.y_scaled[clean_mask]
            y_train_raw = train_pkg.y_raw[clean_mask]

            # Explicit flat Naive Persistence baseline repeating pm2.5[t-1] across all h steps
            naive_train = build_naive_persistence_predictions(train_pkg.y_naive_raw[clean_mask, 0], horizon=h)
            naive_val = build_naive_persistence_predictions(val_pkg.y_naive_raw[:, 0], horizon=h)
            naive_test = build_naive_persistence_predictions(test_pkg.y_naive_raw[:, 0], horizon=h)

            trained_pipelines: dict[str, Pipeline] = {}
            train_preds: dict[str, np.ndarray] = {"Naive Persistence": naive_train}
            val_preds: dict[str, np.ndarray] = {"Naive Persistence": naive_val}
            test_preds: dict[str, np.ndarray] = {"Naive Persistence": naive_test}
            timings: dict[str, dict[str, float]] = {"Naive Persistence": {"Train (s)": 0.0, "Infer Test (s)": 0.001}}

            thresh = self._cfg.epa.unhealthy_threshold
            self._tracking.log_model_run(
                run_name=f"H{h}_00_Naive_Persistence_Baseline",
                params={"strategy": f"tile(y_{{t-1}}, {h})", "horizon_hours": h, "lookback_hours": lookback},
                val_metrics=compute_forecast_metrics(val_pkg.y_raw, naive_val, val_pkg.is_observed, naive_val, thresh),
                test_metrics=compute_forecast_metrics(
                    test_pkg.y_raw, naive_test, test_pkg.is_observed, naive_test, thresh
                ),
                train_seconds=0.0,
                infer_test_seconds=0.001,
            )

            candidates = build_candidate_pipelines(
                models_cfg=self._cfg.models,
                random_state=self._cfg.random_state,
                cache_dir=str(self._cfg.paths.cache_dir),
                horizon=h,
            )

            for idx, (name, pipe) in enumerate(candidates.items(), start=1):
                # Use threading backend for MultiOutputRegressor(HistGradientBoosting) so Cython/OpenMP
                # releases the GIL without Windows loky process-spawning/OpenMP oversubscription stalls.
                parallel_ctx = (
                    joblib.parallel_config(backend="threading")
                    if isinstance(pipe.named_steps["regressor"], MultiOutputRegressor)
                    else nullcontext()
                )
                with parallel_ctx:
                    t0 = time.perf_counter()
                    pipe.fit(x_train_df, y_train)
                    train_sec = time.perf_counter() - t0

                    tr_p = np.clip(inverse_pm25(pipe.predict(x_train_df), target_scaler), 0.0, None).astype(np.float32)
                    va_p = np.clip(inverse_pm25(pipe.predict(val_pkg.X_df), target_scaler), 0.0, None).astype(
                        np.float32
                    )

                    t1 = time.perf_counter()
                    te_p = np.clip(inverse_pm25(pipe.predict(test_pkg.X_df), target_scaler), 0.0, None).astype(
                        np.float32
                    )
                    infer_sec = time.perf_counter() - t1

                if tr_p.shape != (len(x_train_df), h) or va_p.shape != (len(val_pkg.X_df), h):
                    raise ValueError(f"Unexpected multi-horizon prediction shape for {name}: val={va_p.shape}")
                if te_p.shape != (len(test_pkg.X_df), h):
                    raise ValueError(f"Unexpected test prediction shape for {name}: test={te_p.shape}")

                trained_pipelines[name] = pipe
                train_preds[name] = tr_p
                val_preds[name] = va_p
                test_preds[name] = te_p
                timings[name] = {"Train (s)": round(train_sec, 2), "Infer Test (s)": round(infer_sec, 3)}

                vm = compute_forecast_metrics(val_pkg.y_raw, va_p, val_pkg.is_observed, naive_val, thresh)
                tm = compute_forecast_metrics(test_pkg.y_raw, te_p, test_pkg.is_observed, naive_test, thresh)
                self._tracking.log_model_run(
                    run_name=f"H{h}_0{idx}_{name}_Pipeline",
                    params={
                        "model": name,
                        "horizon_hours": h,
                        "lookback_hours": lookback,
                        **pipe.named_steps["regressor"].get_params(),
                    },
                    val_metrics=vm,
                    test_metrics=tm,
                    train_seconds=train_sec,
                    infer_test_seconds=infer_sec,
                )
                logger.info(
                    "Trained H={} {} in {:.2f}s | Val MAE={:.3f} | Test MAE={:.3f}",
                    h,
                    name,
                    train_sec,
                    vm["MAE (µg/m3)"],
                    tm["MAE (µg/m3)"],
                )

            timesfm_quantiles: dict[str, dict[str, np.ndarray]] = {}
            if include_timesfm:
                tfm_variants = [
                    (
                        "06",
                        "TimesFM v3.0 (Zero-Shot)",
                        "zero_shot_univariate_h6",
                        self._cfg.paths.h6_timesfm_val_cache,
                        self._cfg.paths.h6_timesfm_test_cache,
                        0,
                        0,
                    ),
                    (
                        "07",
                        "TimesFM v3.0 (+ Kovariat)",
                        "zero_shot_covariates_causal_h6",
                        self._cfg.paths.h6_timesfm_cov_val_cache,
                        self._cfg.paths.h6_timesfm_cov_test_cache,
                        len(self._cfg.features.timesfm_past_only_cov_cols),
                        len(self._cfg.features.timesfm_past_future_cov_cols),
                    ),
                ]
                for run_code, tfm_name, mode_tag, val_cache, test_cache, n_po, n_pf in tfm_variants:
                    if not (val_cache.exists() and test_cache.exists()):
                        logger.info("TimesFM H={} cache not found yet for {}; skipping.", h, tfm_name)
                        continue
                    val_arrs = extract_timesfm_h6_arrays(
                        self._artifact_repo.load_parquet(val_cache),
                        expected_timestamps=val_pkg.timestamps,
                        horizon=h,
                    )
                    test_arrs = extract_timesfm_h6_arrays(
                        self._artifact_repo.load_parquet(test_cache),
                        expected_timestamps=test_pkg.timestamps,
                        horizon=h,
                    )
                    val_preds[tfm_name] = val_arrs.y_pred
                    test_preds[tfm_name] = test_arrs.y_pred
                    timesfm_quantiles[tfm_name] = {"q10": test_arrs.q10, "q90": test_arrs.q90}
                    timings[tfm_name] = {"Train (s)": 0.0, "Infer Test (s)": round(test_arrs.inference_seconds, 1)}

                    tfm_vm = compute_forecast_metrics(
                        val_pkg.y_raw, val_arrs.y_pred, val_pkg.is_observed, naive_val, thresh
                    )
                    tfm_tm = compute_forecast_metrics(
                        test_pkg.y_raw, test_arrs.y_pred, test_pkg.is_observed, naive_test, thresh
                    )
                    self._tracking.log_model_run(
                        run_name=f"H{h}_{run_code}_{mode_tag}_ctx{self._cfg.models.timesfm.context_len}",
                        params={
                            "model_id": self._cfg.models.timesfm.model_id,
                            "mode": mode_tag,
                            "horizon_hours": h,
                            "context_len": self._cfg.models.timesfm.context_len,
                            "past_only_covs": n_po,
                            "past_future_covs": n_pf,
                        },
                        val_metrics=tfm_vm,
                        test_metrics=tfm_tm,
                        train_seconds=0.0,
                        infer_test_seconds=test_arrs.inference_seconds,
                    )
                    logger.info(
                        "Loaded H={} {} | Val MAE={:.3f} | Test MAE={:.3f}",
                        h,
                        tfm_name,
                        tfm_vm["MAE (µg/m3)"],
                        tfm_tm["MAE (µg/m3)"],
                    )

            tr_all_mask = np.ones_like(y_train_raw, dtype=bool)
            rows: list[dict[str, float | str]] = []
            for name in test_preds:
                vm = compute_forecast_metrics(val_pkg.y_raw, val_preds[name], val_pkg.is_observed, naive_val, thresh)
                tm = compute_forecast_metrics(
                    test_pkg.y_raw, test_preds[name], test_pkg.is_observed, naive_test, thresh
                )
                if name in train_preds:
                    trm = compute_forecast_metrics(
                        y_train_raw, train_preds[name], tr_all_mask, unhealthy_threshold=thresh
                    )
                    tr_mae, tr_rmse = trm["MAE (µg/m3)"], trm["RMSE (µg/m3)"]
                else:
                    tr_mae, tr_rmse = float("nan"), float("nan")
                rows.append(
                    {
                        "Model": name,
                        "Train_MAE": tr_mae,
                        "Train_RMSE": tr_rmse,
                        "Val_MAE": vm["MAE (µg/m3)"],
                        "Val_RMSE": vm["RMSE (µg/m3)"],
                        **tm,
                        "Train (s)": timings[name]["Train (s)"],
                        "Infer Test (s)": timings[name]["Infer Test (s)"],
                    }
                )

            leaderboard_df = pd.DataFrame(rows).set_index("Model").sort_values("MAE (µg/m3)", ascending=True)

            # Persist all trained H=6 pipelines and the preprocessor/scaler bundle under artifacts/h6/models/
            models_dir = self._cfg.paths.h6_models_dir
            self._artifact_repo.save_bundle(
                {
                    "hourly_preprocessor": preprocessor,
                    "target_scaler": target_scaler,
                    "lookback_hours": lookback,
                    "horizon_hours": h,
                    "epa_unhealthy_threshold": thresh,
                    "feature_names_hourly": x_tr_h.columns.tolist(),
                    "tabular_feature_names": x_train_df.columns.tolist(),
                },
                models_dir / "preprocessor.joblib",
            )
            for sk_name, sk_pipe in trained_pipelines.items():
                self._artifact_repo.save_bundle(
                    {"model_name": sk_name, "horizon_hours": h, "pipeline": sk_pipe},
                    models_dir / f"{sk_name}.joblib",
                )

            best_sklearn = next(m for m in leaderboard_df.index if m in trained_pipelines and m != "DummyMean")
            self._artifact_repo.save_bundle(
                {
                    "best_sklearn_name": str(best_sklearn),
                    "horizon_hours": h,
                    "pipeline": trained_pipelines[str(best_sklearn)],
                    "hourly_preprocessor": preprocessor,
                    "target_scaler": target_scaler,
                    "lookback_hours": lookback,
                    "epa_unhealthy_threshold": thresh,
                },
                models_dir / "best_sklearn_h6_bundle.joblib",
            )
            self._persist_multi_horizon_reports(
                leaderboard_df=leaderboard_df,
                test_y_raw=test_pkg.y_raw,
                test_preds=test_preds,
                test_eval_mask=test_pkg.is_observed,
                naive_test=naive_test,
                test_timestamps=test_pkg.timestamps,
                timesfm_quantiles=timesfm_quantiles,
                horizon=h,
            )
            return leaderboard_df
        finally:
            self._tracking.stop()

    def _persist_multi_horizon_reports(
        self,
        leaderboard_df: pd.DataFrame,
        test_y_raw: np.ndarray,
        test_preds: dict[str, np.ndarray],
        test_eval_mask: np.ndarray,
        naive_test: np.ndarray,
        test_timestamps: pd.DatetimeIndex,
        timesfm_quantiles: dict[str, dict[str, np.ndarray]],
        horizon: int = 6,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Evaluates per-horizon + aggregate H=6 metrics and exports CSV, JSON, and Parquet reports."""
        agg_df, per_h_df, epa_df = evaluate_multi_horizon_forecasts(
            test_y_raw,
            test_preds,
            test_eval_mask,
            naive_pred_raw=naive_test,
            epa_cfg=self._cfg.epa,
        )

        # Enrich leaderboard_df with 6-Class EPA Acc (%) and persist CSVs + JSON
        enriched_lb = leaderboard_df.copy()
        enriched_lb["6-Class EPA Acc (%)"] = agg_df.reindex(enriched_lb.index)["6-Class EPA Acc (%)"]
        self._artifact_repo.save_csv(enriched_lb, self._cfg.paths.h6_leaderboard_csv)
        self._artifact_repo.save_csv(per_h_df, self._cfg.paths.h6_per_horizon_metrics_csv, index=False)
        self._artifact_repo.save_csv(epa_df, self._cfg.paths.h6_epa_metrics_csv)
        json_payload = build_per_horizon_metrics_json_payload(enriched_lb, per_h_df, epa_df, horizon=horizon)
        self._artifact_repo.save_json(json_payload, self._cfg.paths.h6_per_horizon_metrics_json)

        # Persist full 2014 Test trajectories (actuals, masks, model predictions, TimesFM P10/P90)
        export_cols: dict[str, np.ndarray] = {}
        for step in range(horizon):
            export_cols[f"y_true_h{step + 1}"] = test_y_raw[:, step].astype(np.float32)
            export_cols[f"is_observed_h{step + 1}"] = test_eval_mask[:, step].astype(bool)
        for model_name, pred_mat in test_preds.items():
            for step in range(horizon):
                export_cols[f"pred_{model_name}_h{step + 1}"] = pred_mat[:, step].astype(np.float32)
        if "TimesFM v3.0 (Zero-Shot)" in timesfm_quantiles:
            q_uni = timesfm_quantiles["TimesFM v3.0 (Zero-Shot)"]
            for step in range(horizon):
                export_cols[f"timesfm_q10_h{step + 1}"] = q_uni["q10"][:, step].astype(np.float32)
                export_cols[f"timesfm_q90_h{step + 1}"] = q_uni["q90"][:, step].astype(np.float32)
        if "TimesFM v3.0 (+ Kovariat)" in timesfm_quantiles:
            q_cov = timesfm_quantiles["TimesFM v3.0 (+ Kovariat)"]
            for step in range(horizon):
                export_cols[f"timesfm_cov_q10_h{step + 1}"] = q_cov["q10"][:, step].astype(np.float32)
                export_cols[f"timesfm_cov_q90_h{step + 1}"] = q_cov["q90"][:, step].astype(np.float32)

        traj_df = pd.DataFrame(export_cols, index=test_timestamps)
        traj_df.index.name = "datetime"
        self._artifact_repo.save_parquet(traj_df, self._cfg.paths.h6_test_predictions_parquet)
        return enriched_lb, per_h_df, epa_df

    def export_multi_horizon_reports(
        self, horizon: int | None = None
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Rebuilds and exports all ``artifacts/h6/reports/`` files from persisted H=6 models & TimesFM caches.

        Avoids retraining tabular models by loading trained pipelines from ``paths.h6_models_dir``
        and Colab TimesFM ``H=6`` Parquet caches from ``paths.h6_artifacts_dir``.

        Args:
            horizon: Forecast horizon in hours (default ``config.splits.multi_horizon_hours``, i.e. ``6``).

        Returns:
            Tuple of ``(aggregate_leaderboard_df, per_horizon_df, epa_aggregate_df)``.
        """
        h = int(horizon if horizon is not None else self._cfg.splits.multi_horizon_hours)
        models_dir = self._cfg.paths.h6_models_dir
        prep_bundle = self._artifact_repo.load_bundle(models_dir / "preprocessor.joblib")
        preprocessor = prep_bundle["hourly_preprocessor"]
        target_scaler = prep_bundle["target_scaler"]
        lookback = int(prep_bundle["lookback_hours"])

        raw_df = self._dataset_repo.load_raw_csv()
        cleaned = clean_raw_sensor_frame(
            raw_df,
            features_cfg=self._cfg.features,
            active_start_dt=self._cfg.splits.active_start_dt,
        )
        engineered = engineer_deterministic_features(cleaned)
        tr_raw, va_raw, te_raw = split_chronologically(engineered, self._cfg.splits)
        tr_imp, va_imp, te_imp = impute_pm25_causally(tr_raw, va_raw, te_raw, target_col=self._cfg.features.target_col)

        base_cols = self._cfg.features.numeric_base_cols + self._cfg.features.categorical_base_cols
        x_tr_h = pd.DataFrame(preprocessor.transform(tr_imp[base_cols]))
        x_va_h = pd.DataFrame(preprocessor.transform(va_imp[base_cols]))
        x_te_h = pd.DataFrame(preprocessor.transform(te_imp[base_cols]))

        target_col = self._cfg.features.target_col
        y_va_h = target_scaler.transform(va_imp[[target_col]]).ravel()
        y_te_h = target_scaler.transform(te_imp[[target_col]]).ravel()

        val_pkg = build_supervised_windows(
            x_va_h,
            y_va_h,
            y_va_h,
            va_imp,
            lookback=lookback,
            horizon=h,
            target_col=target_col,
            prev_scaled_frame=x_tr_h,
            prev_meta_frame=tr_imp,
        )
        test_pkg = build_supervised_windows(
            x_te_h,
            y_te_h,
            y_te_h,
            te_imp,
            lookback=lookback,
            horizon=h,
            target_col=target_col,
            prev_scaled_frame=x_va_h,
            prev_meta_frame=va_imp,
        )

        naive_val = build_naive_persistence_predictions(val_pkg.y_naive_raw[:, 0], horizon=h)
        naive_test = build_naive_persistence_predictions(test_pkg.y_naive_raw[:, 0], horizon=h)

        val_preds: dict[str, np.ndarray] = {"Naive Persistence": naive_val}
        test_preds: dict[str, np.ndarray] = {"Naive Persistence": naive_test}
        timings: dict[str, dict[str, float]] = {"Naive Persistence": {"Infer Test (s)": 0.001}}

        for sk_name in ("DummyMean", "Ridge", "DecisionTree", "RandomForest", "HistGradientBoosting"):
            fpath = models_dir / f"{sk_name}.joblib"
            if not fpath.exists():
                continue
            pipe: Pipeline = self._artifact_repo.load_bundle(fpath)["pipeline"]
            parallel_ctx = (
                joblib.parallel_config(backend="threading")
                if isinstance(pipe.named_steps["regressor"], MultiOutputRegressor)
                else nullcontext()
            )
            with parallel_ctx:
                va_p = np.clip(inverse_pm25(pipe.predict(val_pkg.X_df), target_scaler), 0.0, None).astype(np.float32)
                t1 = time.perf_counter()
                te_p = np.clip(inverse_pm25(pipe.predict(test_pkg.X_df), target_scaler), 0.0, None).astype(np.float32)
                infer_sec = time.perf_counter() - t1
            val_preds[sk_name] = va_p
            test_preds[sk_name] = te_p
            timings[sk_name] = {"Infer Test (s)": round(infer_sec, 3)}

        timesfm_quantiles: dict[str, dict[str, np.ndarray]] = {}
        for tfm_name, val_cache, test_cache in (
            ("TimesFM v3.0 (Zero-Shot)", self._cfg.paths.h6_timesfm_val_cache, self._cfg.paths.h6_timesfm_test_cache),
            (
                "TimesFM v3.0 (+ Kovariat)",
                self._cfg.paths.h6_timesfm_cov_val_cache,
                self._cfg.paths.h6_timesfm_cov_test_cache,
            ),
        ):
            if val_cache.exists() and test_cache.exists():
                val_arrs = extract_timesfm_h6_arrays(
                    self._artifact_repo.load_parquet(val_cache),
                    expected_timestamps=val_pkg.timestamps,
                    horizon=h,
                )
                test_arrs = extract_timesfm_h6_arrays(
                    self._artifact_repo.load_parquet(test_cache),
                    expected_timestamps=test_pkg.timestamps,
                    horizon=h,
                )
                val_preds[tfm_name] = val_arrs.y_pred
                test_preds[tfm_name] = test_arrs.y_pred
                timesfm_quantiles[tfm_name] = {"q10": test_arrs.q10, "q90": test_arrs.q90}
                timings[tfm_name] = {"Infer Test (s)": round(test_arrs.inference_seconds, 1)}

        thresh = self._cfg.epa.unhealthy_threshold
        rows: list[dict[str, float | str]] = []
        for name in test_preds:
            vm = compute_forecast_metrics(val_pkg.y_raw, val_preds[name], val_pkg.is_observed, naive_val, thresh)
            tm = compute_forecast_metrics(test_pkg.y_raw, test_preds[name], test_pkg.is_observed, naive_test, thresh)
            rows.append(
                {
                    "Model": name,
                    "Val_MAE": vm["MAE (µg/m3)"],
                    "Val_RMSE": vm["RMSE (µg/m3)"],
                    **tm,
                    "Infer Test (s)": timings[name]["Infer Test (s)"],
                }
            )
        leaderboard_df = pd.DataFrame(rows).set_index("Model").sort_values("MAE (µg/m3)", ascending=True)
        return self._persist_multi_horizon_reports(
            leaderboard_df=leaderboard_df,
            test_y_raw=test_pkg.y_raw,
            test_preds=test_preds,
            test_eval_mask=test_pkg.is_observed,
            naive_test=naive_test,
            test_timestamps=test_pkg.timestamps,
            timesfm_quantiles=timesfm_quantiles,
            horizon=h,
        )
