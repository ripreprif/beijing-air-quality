"""Reusable inference and custom date-range inspection service.

Provides a UI-agnostic engine that can be imported directly by a CLI, a Streamlit
web dashboard, or a FastAPI endpoint without duplicating feature or metric logic.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from beijing_pm25.config import AppConfig
from beijing_pm25.domain.features import (
    build_full_cleaned_dataset,
    build_supervised_windows,
    clean_raw_sensor_frame,
    engineer_deterministic_features,
    impute_pm25_causally,
    split_chronologically,
)
from beijing_pm25.domain.metrics import (
    RangeDiagnosis,
    compute_forecast_metrics,
    diagnose_date_range,
    normalize_test_date_bounds,
)
from beijing_pm25.domain.models import classify_epa_category, is_unhealthy_alert
from beijing_pm25.io.repositories import ArtifactRepository, DatasetRepository


@dataclass(frozen=True)
class EarlyWarningPrediction:
    """Immutable single-hour early-warning forecast payload.

    Attributes:
        timestamp: Target forecast timestamp ``t`` (if known).
        model_used: Name of the predictive pipeline used.
        predicted_pm25_ugm3: Predicted PM2.5 concentration in ``µg/m³``.
        epa_category: 6-class US EPA air-quality category string.
        issue_public_warning: ``True`` if predicted PM2.5 exceeds ``unhealthy_threshold``.
        actual_pm25_ugm3: Optional ground-truth observed reading for historical backtests.
    """

    timestamp: str | None
    model_used: str
    predicted_pm25_ugm3: float
    epa_category: str
    issue_public_warning: bool
    actual_pm25_ugm3: float | None = None


@dataclass(frozen=True)
class DateRangeInspectionResult:
    """Immutable result bundle for custom 2014 Test date-range inspections.

    Attributes:
        leaderboard: Sorted evaluation DataFrame across models for the selected range.
        forecasts_df: Hourly slice of actuals, predictions, observation flags, and quantiles.
        diagnosis: Automated plain-language regime and winner explanation.
    """

    leaderboard: pd.DataFrame
    forecasts_df: pd.DataFrame
    diagnosis: RangeDiagnosis


class EarlyWarningInferenceService:
    """High-level application service for early-warning prediction and date-range analysis."""

    def __init__(
        self,
        config: AppConfig,
        dataset_repo: DatasetRepository | None = None,
        artifact_repo: ArtifactRepository | None = None,
    ) -> None:
        """Initializes the inference service without loading large files on construction.

        Args:
            config: Validated ``AppConfig`` instance.
            dataset_repo: Optional raw dataset repository override.
            artifact_repo: Optional artifact repository override.
        """
        self._cfg = config
        self._dataset_repo = dataset_repo or DatasetRepository(config.paths.data_csv)
        self._artifact_repo = artifact_repo or ArtifactRepository(config.paths.artifacts_dir)

    def load_leaderboard(self) -> pd.DataFrame:
        """Loads the persisted 2014 final leaderboard CSV.

        Returns:
            DataFrame indexed by ``Model``.
        """
        return self._artifact_repo.load_csv(self._cfg.paths.leaderboard_csv, index_col=0)

    def export_cleaned_dataset_csv(self, output_path: str | None = None) -> tuple[pd.DataFrame, str]:
        """Generates and saves the full 43,800-row leakage-free cleaned dataset CSV.

        Args:
            output_path: Optional override path for the exported CSV.

        Returns:
            Tuple of ``(cleaned_dataframe, saved_csv_path_str)``.
        """
        raw_df = self._dataset_repo.load_raw_csv()
        cleaned_df = build_full_cleaned_dataset(
            raw_df,
            features_cfg=self._cfg.features,
            split_cfg=self._cfg.splits,
        )
        target = output_path or str(self._cfg.paths.cleaned_data_csv)
        saved_path = self._artifact_repo.save_csv(cleaned_df, target, index=True)
        return cleaned_df, str(saved_path)

    def inspect_test_date_range(
        self,
        start_date: str,
        end_date: str,
    ) -> DateRangeInspectionResult:
        """Evaluates all persisted models on a user-selected date range in 2014.

        Args:
            start_date: Inclusive start date/timestamp string (e.g. ``"2014-10-07"``).
            end_date: Inclusive end date/timestamp string (e.g. ``"2014-10-12"``).

        Returns:
            ``DateRangeInspectionResult`` containing the range leaderboard, forecast slice,
            and automated regime diagnosis.
        """
        export_df = self._artifact_repo.load_parquet(self._cfg.paths.test_predictions_parquet)
        s_ts, e_ts = normalize_test_date_bounds(
            start_date,
            end_date,
            test_start_dt=self._cfg.splits.test_start_dt,
            test_end_dt=self._cfg.splits.test_end_dt,
        )
        sub_df = export_df.loc[s_ts:e_ts].copy()
        obs_mask = sub_df["is_observed"].to_numpy(dtype=bool)
        yt = sub_df["y_true_ugm3"].to_numpy(dtype=np.float64)
        yn = sub_df["pred_Naive Persistence"].to_numpy(dtype=np.float64)

        pred_cols = [col for col in sub_df.columns if col.startswith("pred_") and col != "pred_DummyMean"]
        rows: list[dict[str, float | str]] = []
        for col in pred_cols:
            model_name = col.removeprefix("pred_")
            metrics = compute_forecast_metrics(
                yt,
                sub_df[col].to_numpy(dtype=np.float64),
                obs_mask,
                naive_pred_raw=yn,
                unhealthy_threshold=self._cfg.epa.unhealthy_threshold,
            )
            rows.append({"Model": model_name, **metrics})

        range_leaderboard = pd.DataFrame(rows).set_index("Model").sort_values("MAE (µg/m3)", ascending=True)
        diagnosis = diagnose_date_range(
            start_ts=s_ts,
            end_ts=e_ts,
            y_true_raw=yt,
            naive_pred_raw=yn,
            eval_mask=obs_mask,
            range_leaderboard=range_leaderboard,
        )
        return DateRangeInspectionResult(
            leaderboard=range_leaderboard,
            forecasts_df=sub_df,
            diagnosis=diagnosis,
        )

    def predict_from_24h_features(
        self,
        window_24h_features_df: pd.DataFrame,
        timestamp: str | None = None,
        actual_pm25_ugm3: float | None = None,
    ) -> EarlyWarningPrediction:
        """Runs 1-step-ahead early-warning prediction from a single 456-feature lag row.

        Args:
            window_24h_features_df: Single-row DataFrame ``(1, lookback * 19)`` adhering to
                the Serving Feature Boundary.
            timestamp: Optional target timestamp string.
            actual_pm25_ugm3: Optional ground-truth PM2.5 reading for comparison.

        Returns:
            ``EarlyWarningPrediction`` with concentration, EPA category, and alarm flag.

        Raises:
            ValueError: If ``window_24h_features_df`` does not contain exactly 1 row.
        """
        bundle = self._artifact_repo.load_bundle(self._cfg.paths.best_model_bundle_joblib)
        pipeline = bundle["pipeline"]
        target_scaler = bundle["target_scaler"]
        model_name = str(bundle["best_sklearn_name"])
        expected_cols = int(bundle["lookback_hours"]) * 19

        if window_24h_features_df.shape != (1, expected_cols):
            raise ValueError(
                f"Expected input shape (1, {expected_cols}) per Serving Feature Boundary, "
                f"got {window_24h_features_df.shape}."
            )

        pred_scaled = pipeline.predict(window_24h_features_df)
        pred_raw = float(
            np.clip(target_scaler.inverse_transform(np.asarray(pred_scaled).reshape(-1, 1))[0, 0], 0.0, None)
        )
        return EarlyWarningPrediction(
            timestamp=timestamp,
            model_used=model_name,
            predicted_pm25_ugm3=round(pred_raw, 2),
            epa_category=classify_epa_category(pred_raw, self._cfg.epa),
            issue_public_warning=is_unhealthy_alert(pred_raw, self._cfg.epa),
            actual_pm25_ugm3=round(float(actual_pm25_ugm3), 2) if actual_pm25_ugm3 is not None else None,
        )

    def predict_at_test_timestamp(self, timestamp: str) -> EarlyWarningPrediction:
        """Reconstructs the causal 24-hour lag window for a 2014 timestamp and predicts hour ``t``.

        Args:
            timestamp: Target timestamp inside 2014 (e.g. ``"2014-02-25 00:00:00"``).

        Returns:
            ``EarlyWarningPrediction`` including observed ground truth if genuine.

        Raises:
            KeyError: If ``timestamp`` is not present in the 2014 Test set.
        """
        bundle = self._artifact_repo.load_bundle(self._cfg.paths.best_model_bundle_joblib)
        preprocessor = bundle["hourly_preprocessor"]
        target_scaler = bundle["target_scaler"]
        lookback = int(bundle["lookback_hours"])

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
        x_va_h = pd.DataFrame(preprocessor.transform(va_imp[base_cols]))
        x_te_h = pd.DataFrame(preprocessor.transform(te_imp[base_cols]))
        y_te_h = target_scaler.transform(te_imp[[self._cfg.features.target_col]]).ravel()

        test_pkg = build_supervised_windows(
            x_te_h,
            y_te_h,
            y_te_h,
            te_imp,
            lookback=lookback,
            target_col=self._cfg.features.target_col,
            prev_scaled_frame=x_va_h,
            prev_meta_frame=va_imp,
        )

        ts = pd.Timestamp(timestamp)
        if ts not in test_pkg.X_df.index:
            raise KeyError(f"Timestamp {ts} not found in 2014 Test set.")

        loc = test_pkg.X_df.index.get_loc(ts)
        if not isinstance(loc, int):
            raise KeyError(f"Timestamp {ts} did not resolve to a unique hourly index.")
        row_pos = loc
        actual_val = float(test_pkg.y_raw[row_pos]) if bool(test_pkg.is_observed[row_pos]) else None
        return self.predict_from_24h_features(
            test_pkg.X_df.loc[[ts]],
            timestamp=str(ts),
            actual_pm25_ugm3=actual_val,
        )
