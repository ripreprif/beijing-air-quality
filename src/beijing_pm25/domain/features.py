"""Pure feature engineering, causal imputation, and sliding-window transformations.

All functions in this module are deterministic and completely free of disk or
network side effects. They enforce strict temporal causality and the Serving
Feature Boundary (no hour-t target values inside input feature matrices).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from beijing_pm25.config import FeaturesConfig, SplitConfig


@dataclass(frozen=True)
class SupervisedWindowPackage:
    """Immutable container holding supervised sliding-window arrays and metadata.

    Attributes:
        X_3d: 3D sequence tensor of shape ``(n_samples, lookback, n_features)``.
        X_df: 2D tabular DataFrame of shape ``(n_samples, lookback * n_features)``.
        y_raw: Target PM2.5 array in original ``µg/m³`` units: shape ``(n_samples,)``
            for ``horizon=1`` or ``(n_samples, horizon)`` for ``horizon > 1``.
        y_scaled: Target PM2.5 array scaled to ``[0, 1]`` using Train min/max: shape
            ``(n_samples,)`` for ``horizon=1`` or ``(n_samples, horizon)`` for ``horizon > 1``.
        y_log_scaled: ``log1p(PM2.5)`` array scaled to ``[0, 1]`` using Train min/max: shape
            ``(n_samples,)`` for ``horizon=1`` or ``(n_samples, horizon)`` for ``horizon > 1``.
        y_naive_raw: Naive persistence baseline ``y_{t-1}`` in ``µg/m³``: shape ``(n_samples,)``
            for ``horizon=1`` or tiled ``(n_samples, horizon)`` for ``horizon > 1``.
        is_observed: Boolean mask indicating genuine sensor observations at target hour ``t``
            (shape ``(n_samples,)``) or target steps ``t..t+horizon-1`` (shape ``(n_samples, horizon)``).
        max_window_gap: Maximum consecutive missing-hour gap inside the lookback window.
        timestamps: DatetimeIndex corresponding to each forecast origin target hour ``t``.
    """

    X_3d: np.ndarray
    X_df: pd.DataFrame
    y_raw: np.ndarray
    y_scaled: np.ndarray
    y_log_scaled: np.ndarray
    y_naive_raw: np.ndarray
    is_observed: np.ndarray
    max_window_gap: np.ndarray
    timestamps: pd.DatetimeIndex


@dataclass(frozen=True)
class TimesFMRollingQueries:
    """Immutable rolling-context query bundle for TimesFM v3.0 inference.

    Attributes:
        timestamps: Target forecast timestamps ``t``.
        contexts: List of 1D historical target arrays spanning ``[t - context_len, t - 1]``.
        past_only_covariates: Optional list of 2D weather arrays ``(C_po, context_len)``.
        past_future_covariates: Optional list of 2D calendar arrays ``(C_pf, context_len + horizon)``.
    """

    timestamps: pd.DatetimeIndex
    contexts: list[np.ndarray]
    past_only_covariates: list[np.ndarray] | None
    past_future_covariates: list[np.ndarray] | None


@dataclass(frozen=True)
class TimesFMH6ForecastArrays:
    """Validated multi-horizon TimesFM v3.0 predictions and quantiles extracted from Parquet.

    Attributes:
        timestamps: Forecast origin timestamps ``t`` of length ``N`` (``8,755`` for full Val/Test).
        y_pred: Point forecasts of shape ``(N, horizon)`` in ``µg/m³``.
        q10: 10th-percentile quantile forecasts of shape ``(N, horizon)`` in ``µg/m³``.
        q90: 90th-percentile quantile forecasts of shape ``(N, horizon)`` in ``µg/m³``.
        q50: Optional 50th-percentile quantile forecasts of shape ``(N, horizon)``.
        inference_seconds: Total GPU/CPU inference runtime recorded in the Parquet file.
    """

    timestamps: pd.DatetimeIndex
    y_pred: np.ndarray
    q10: np.ndarray
    q90: np.ndarray
    q50: np.ndarray | None
    inference_seconds: float


def clean_raw_sensor_frame(
    raw_df: pd.DataFrame,
    features_cfg: FeaturesConfig | None = None,
    active_start_dt: str = "2010-01-02 00:00:00",
) -> pd.DataFrame:
    """Cleans raw Beijing PM2.5 DataFrame, sets hourly DatetimeIndex, and flags genuine observations.

    Args:
        raw_df: Raw DataFrame loaded from the PRSA CSV dataset.
        features_cfg: Optional feature schema configuration.
        active_start_dt: Inclusive start timestamp dropping the 100%-missing first day.

    Returns:
        Cleaned hourly DataFrame containing ``is_observed`` and ``gap_length`` audit columns.

    Raises:
        ValueError: If the hourly timestamp sequence contains gaps or duplicates.
    """
    cfg = features_cfg or FeaturesConfig()
    frame = raw_df.copy()
    frame["datetime"] = pd.to_datetime(frame[cfg.raw_time_cols])
    frame = frame.set_index("datetime").sort_index()
    cols_to_drop = [c for c in (cfg.drop_id_cols + cfg.raw_time_cols) if c in frame.columns]
    frame = frame.drop(columns=cols_to_drop)

    expected_idx = pd.date_range(frame.index.min(), frame.index.max(), freq="h")
    if len(frame) != len(expected_idx) or not (frame.index == expected_idx).all():
        raise ValueError("Hourly DatetimeIndex contains missing or duplicate timestamps.")

    frame = frame.loc[active_start_dt:].copy()

    # Physical correction: dew point cannot exceed air temperature
    frame["DEWP"] = np.minimum(frame["DEWP"], frame["TEMP"])

    # Unphysical ambient zero PM2.5 readings in Beijing are treated as missing sensor values
    frame.loc[frame[cfg.target_col] == 0, cfg.target_col] = np.nan

    frame["is_observed"] = frame[cfg.target_col].notna()
    is_na = frame[cfg.target_col].isna()
    gap_group = (~is_na).cumsum()
    frame["gap_length"] = is_na.groupby(gap_group).transform("sum")
    return frame


def engineer_deterministic_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Engineers 9 row-deterministic meteorological and cyclical temporal features.

    Args:
        frame: Cleaned hourly DataFrame indexed by ``DatetimeIndex``.

    Returns:
        DataFrame enriched with ``wind_speed``, ``Iws_log``, ``temp_dewp_spread``,
        ``is_snow``, ``is_rain``, ``hour_sin``, ``hour_cos``, ``month_sin``, and ``month_cos``.
    """
    feat = frame.copy()
    dt_index = pd.DatetimeIndex(feat.index)

    same_dir = feat["cbwd"] == feat["cbwd"].shift(1)
    feat["wind_speed"] = np.where(same_dir, feat["Iws"] - feat["Iws"].shift(1), feat["Iws"])
    feat["wind_speed"] = feat["wind_speed"].clip(lower=0.0)
    feat["Iws_log"] = np.log1p(feat["Iws"])

    feat["temp_dewp_spread"] = feat["TEMP"] - feat["DEWP"]
    feat["is_snow"] = (feat["Is"] > 0).astype(float)
    feat["is_rain"] = (feat["Ir"] > 0).astype(float)

    hour = dt_index.hour.to_numpy(dtype=np.float64)
    month = dt_index.month.to_numpy(dtype=np.float64)
    feat["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    feat["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    feat["month_sin"] = np.sin(2.0 * np.pi * (month - 1.0) / 12.0)
    feat["month_cos"] = np.cos(2.0 * np.pi * (month - 1.0) / 12.0)
    return feat


def split_chronologically(
    frame: pd.DataFrame,
    split_cfg: SplitConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Splits the hourly DataFrame chronologically into Train, Validation, and Test sets.

    Args:
        frame: Feature-engineered hourly DataFrame.
        split_cfg: Optional chronological boundary configuration.

    Returns:
        Tuple of ``(train_df, val_df, test_df)`` without shuffling.
    """
    cfg = split_cfg or SplitConfig()
    tr = frame.loc[: cfg.train_end_dt].copy()
    va = frame.loc[cfg.val_start_dt : cfg.val_end_dt].copy()
    te = frame.loc[cfg.test_start_dt : cfg.test_end_dt].copy()
    return tr, va, te


def impute_pm25_causally(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    target_col: str = "pm2.5",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Imputes missing PM2.5 values without future data leakage.

    Uses linear interpolation strictly inside the Train split, and causal forward-fill
    (``ffill``) in Validation and Test splits so future observations never leak backward.

    Args:
        tr_df: Raw training DataFrame.
        va_df: Raw validation DataFrame.
        te_df: Raw test DataFrame.
        target_col: Name of the target PM2.5 column.

    Returns:
        Tuple of imputed ``(train_df, val_df, test_df)``.
    """
    tr, va, te = tr_df.copy(), va_df.copy(), te_df.copy()
    tr[target_col] = tr[target_col].interpolate(method="linear").ffill().bfill()

    if len(va) > 0:
        if pd.isna(va[target_col].iloc[0]):
            va.iloc[0, va.columns.get_loc(target_col)] = tr[target_col].iloc[-1]
        va[target_col] = va[target_col].ffill()

    if len(te) > 0:
        prev_last = va[target_col].iloc[-1] if len(va) > 0 else tr[target_col].iloc[-1]
        if pd.isna(te[target_col].iloc[0]):
            te.iloc[0, te.columns.get_loc(target_col)] = prev_last
        te[target_col] = te[target_col].ffill()

    return tr, va, te


def build_hourly_preprocessor(features_cfg: FeaturesConfig | None = None) -> ColumnTransformer:
    """Constructs a leakage-free scikit-learn ColumnTransformer producing 19 hourly features.

    Args:
        features_cfg: Optional feature schema configuration.

    Returns:
        Configured ``ColumnTransformer`` configured to output pandas DataFrames.
    """
    cfg = features_cfg or FeaturesConfig()
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler(feature_range=(0, 1))),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    categories=[cfg.cbwd_categories],
                    sparse_output=False,
                    handle_unknown="ignore",
                ),
            ),
        ]
    )
    transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, cfg.numeric_base_cols),
            ("cat", categorical_pipe, cfg.categorical_base_cols),
        ],
        verbose_feature_names_out=False,
    )
    transformer.set_output(transform="pandas")
    return transformer


def make_tabular_feature_names(hourly_cols: list[str], lookback: int) -> list[str]:
    """Generates explicit lag column names (e.g. ``pm2.5_lag24h`` .. ``cbwd_cv_lag01h``).

    Args:
        hourly_cols: Ordered list of hourly feature names.
        lookback: Number of historical hours included in each window.

    Returns:
        Flattened list of ``lookback * len(hourly_cols)`` lag column names.
    """
    return [f"{col}_lag{step:02d}h" for step in range(lookback, 0, -1) for col in hourly_cols]


def inverse_pm25(y_scaled: np.ndarray, target_scaler: MinMaxScaler) -> np.ndarray:
    """Inverts scaled PM2.5 values from ``[0, 1]`` back to ``µg/m³`` for 1D ``(N,)`` or 2D ``(N, H)`` arrays.

    Args:
        y_scaled: Scaled PM2.5 array of shape ``(N,)``, ``(N, H)``, or any array-like shape.
        target_scaler: ``MinMaxScaler`` fitted strictly on the Train target column.

    Returns:
        Unscaled ``np.ndarray`` in ``µg/m³`` preserving the exact input shape.
    """
    arr = np.asarray(y_scaled, dtype=np.float64)
    orig_shape = arr.shape
    unscaled = target_scaler.inverse_transform(arr.reshape(-1, 1))
    return np.asarray(unscaled, dtype=np.float64).reshape(orig_shape)


def inverse_log_pm25(y_log_scaled: np.ndarray, target_log_scaler: MinMaxScaler) -> np.ndarray:
    """Inverts scaled ``log1p(PM2.5)`` values back to ``µg/m³`` for 1D ``(N,)`` or 2D ``(N, H)`` arrays.

    Args:
        y_log_scaled: Scaled ``log1p(PM2.5)`` array of shape ``(N,)`` or ``(N, H)``.
        target_log_scaler: ``MinMaxScaler`` fitted strictly on Train ``log1p(pm2.5)``.

    Returns:
        Unscaled ``np.ndarray`` in ``µg/m³`` preserving the exact input shape.
    """
    arr = np.asarray(y_log_scaled, dtype=np.float64)
    orig_shape = arr.shape
    unscaled_log = target_log_scaler.inverse_transform(arr.reshape(-1, 1))
    return np.asarray(np.expm1(unscaled_log), dtype=np.float64).reshape(orig_shape)


def build_train_clean_mask(
    is_observed: np.ndarray,
    max_window_gap: np.ndarray,
    max_allowed_train_gap: int = 24,
) -> np.ndarray:
    """Computes the boolean filter for genuine, low-gap Train windows (supports 1D H=1 and 2D H>1).

    For multi-horizon targets ``(N, H)``, requires all ``H`` target steps to be genuine sensor
    observations (``is_observed.all(axis=1)``) and the lookback window gap to be at most
    ``max_allowed_train_gap`` hours.

    Args:
        is_observed: Boolean array of shape ``(N,)`` (H=1) or ``(N, H)`` (H>1).
        max_window_gap: 1D integer array of shape ``(N,)`` holding maximum gap length inside each lookback.
        max_allowed_train_gap: Maximum tolerated consecutive missing hours inside the lookback window.

    Returns:
        1D boolean mask of shape ``(N,)``.
    """
    obs_arr = np.asarray(is_observed, dtype=bool)
    if obs_arr.ndim == 2:
        target_obs = obs_arr.all(axis=1)
    elif obs_arr.ndim == 1:
        target_obs = obs_arr
    else:
        raise ValueError(f"is_observed must be 1D or 2D, got ndim={obs_arr.ndim}.")
    gap_arr = np.asarray(max_window_gap)
    return np.asarray(target_obs & (gap_arr <= max_allowed_train_gap), dtype=bool)


def build_supervised_windows(
    scaled_frame: pd.DataFrame,
    y_scaled_arr: np.ndarray,
    y_log_arr: np.ndarray,
    meta_frame: pd.DataFrame,
    lookback: int = 24,
    horizon: int = 1,
    target_col: str = "pm2.5",
    prev_scaled_frame: pd.DataFrame | None = None,
    prev_meta_frame: pd.DataFrame | None = None,
) -> SupervisedWindowPackage:
    """Builds 2D and 3D sliding-window matrices strictly respecting the Serving Feature Boundary.

    Supports both 1-step-ahead forecasting (``horizon=1``, returning 1D target/mask arrays
    for full backward compatibility) and direct multi-horizon forecasting (``horizon > 1``,
    returning 2D ``(n_samples, horizon)`` target/mask matrices for steps ``t .. t + horizon - 1``).
    For ``horizon > 1``, the final ``horizon - 1`` rows of the split are trimmed independently
    so no multi-step target ever crosses into the next chronological split/year.

    Args:
        scaled_frame: Scaled hourly feature DataFrame for the current split.
        y_scaled_arr: 1D scaled target array for the current split.
        y_log_arr: 1D scaled ``log1p`` target array for the current split.
        meta_frame: Unscaled imputed DataFrame containing ``pm2.5``, ``is_observed``, and ``gap_length``.
        lookback: Lookback window size in hours (default ``24``).
        horizon: Forecast horizon in hours (default ``1``; set ``6`` for ``t..t+5``).
        target_col: Target column name verified not to appear directly in ``X_df``.
        prev_scaled_frame: Optional preceding split's scaled features to preserve boundary continuity.
        prev_meta_frame: Optional preceding split's metadata frame for boundary continuity.

    Returns:
        Populated ``SupervisedWindowPackage`` instance.

    Raises:
        ValueError: If parameters are invalid, row counts are insufficient, or the Serving Feature Boundary is violated.
    """
    if lookback < 1:
        raise ValueError(f"lookback must be >= 1, got {lookback}.")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}.")

    scaled_vals = scaled_frame.to_numpy(dtype=np.float32)
    raw_pm25 = meta_frame[target_col].to_numpy(dtype=np.float32)
    obs_flags = meta_frame["is_observed"].to_numpy(dtype=bool)
    gap_lens = meta_frame["gap_length"].to_numpy(dtype=np.int32)
    y_scaled_1d = np.asarray(y_scaled_arr, dtype=np.float32).ravel()
    y_log_1d = np.asarray(y_log_arr, dtype=np.float32).ravel()

    n_rows = len(meta_frame)
    if len(scaled_vals) != n_rows or len(y_scaled_1d) != n_rows or len(y_log_1d) != n_rows:
        raise ValueError("scaled_frame, y_scaled_arr, y_log_arr, and meta_frame must have identical lengths.")

    tail_trim = horizon - 1
    if prev_scaled_frame is not None and prev_meta_frame is not None:
        if len(prev_scaled_frame) < lookback or len(prev_meta_frame) < lookback:
            raise ValueError(f"Preceding frames must contain at least lookback={lookback} rows.")
        ext_x = np.vstack([prev_scaled_frame.to_numpy(dtype=np.float32)[-lookback:], scaled_vals])
        ext_pm25 = np.concatenate([prev_meta_frame[target_col].to_numpy(dtype=np.float32)[-lookback:], raw_pm25])
        ext_gap = np.concatenate([np.zeros(lookback, dtype=np.int32), gap_lens])
        target_start = 0
    else:
        ext_x, ext_pm25, ext_gap = scaled_vals, raw_pm25, gap_lens
        target_start = lookback

    n_samples = (n_rows - target_start) - tail_trim
    if n_samples <= 0:
        raise ValueError(
            f"Not enough rows ({n_rows}) to construct windows with lookback={lookback} and horizon={horizon}."
        )

    end_pos = target_start + n_samples
    timestamps = pd.DatetimeIndex(meta_frame.index[target_start:end_pos])

    n_features = ext_x.shape[1]
    x_3d = np.empty((n_samples, lookback, n_features), dtype=np.float32)
    y_naive_1d = np.empty(n_samples, dtype=np.float32)
    max_gap = np.empty(n_samples, dtype=np.int32)

    for i in range(n_samples):
        x_3d[i] = ext_x[i : i + lookback]
        y_naive_1d[i] = ext_pm25[i + lookback - 1]
        max_gap[i] = ext_gap[i : i + lookback].max()

    if horizon == 1:
        y_rw = raw_pm25[target_start:end_pos].astype(np.float32)
        y_sc = y_scaled_1d[target_start:end_pos].astype(np.float32)
        y_lg = y_log_1d[target_start:end_pos].astype(np.float32)
        obs = obs_flags[target_start:end_pos].astype(bool)
        y_naive: np.ndarray = y_naive_1d
    else:
        y_rw = np.empty((n_samples, horizon), dtype=np.float32)
        y_sc = np.empty((n_samples, horizon), dtype=np.float32)
        y_lg = np.empty((n_samples, horizon), dtype=np.float32)
        obs = np.empty((n_samples, horizon), dtype=bool)
        for step in range(horizon):
            y_rw[:, step] = raw_pm25[target_start + step : end_pos + step]
            y_sc[:, step] = y_scaled_1d[target_start + step : end_pos + step]
            y_lg[:, step] = y_log_1d[target_start + step : end_pos + step]
            obs[:, step] = obs_flags[target_start + step : end_pos + step]
        y_naive = np.tile(y_naive_1d[:, None], (1, horizon))

    col_names = make_tabular_feature_names(scaled_frame.columns.tolist(), lookback)
    x_df = pd.DataFrame(x_3d.reshape(n_samples, -1), index=timestamps, columns=col_names)

    if target_col in x_df.columns:
        raise ValueError(f"Serving Feature Boundary violated: raw '{target_col}' present in X_df!")

    return SupervisedWindowPackage(
        X_3d=x_3d,
        X_df=x_df,
        y_raw=y_rw,
        y_scaled=y_sc,
        y_log_scaled=y_lg,
        y_naive_raw=y_naive,
        is_observed=obs,
        max_window_gap=max_gap,
        timestamps=timestamps,
    )


def build_timesfm_causal_panel(
    causal_df: pd.DataFrame,
    cbwd_categories: list[str] | None = None,
) -> pd.DataFrame:
    """Builds a continuous original-scale causal panel with one-hot wind directions for TimesFM v3.0.

    Args:
        causal_df: Concatenated ``[train_imp_df, val_imp_df, test_imp_df]`` frame.
        cbwd_categories: Expected wind direction categories.

    Returns:
        Panel DataFrame ready for rolling context extraction.
    """
    cats = cbwd_categories or ["NE", "NW", "SE", "cv"]
    panel = causal_df.copy()
    cbwd_ohe = pd.get_dummies(panel["cbwd"], prefix="cbwd", dtype=np.float32)
    for cat in cats:
        col = f"cbwd_{cat}"
        if col not in cbwd_ohe.columns:
            cbwd_ohe[col] = np.float32(0.0)
    ordered_ohe = cbwd_ohe[[f"cbwd_{c}" for c in cats]]
    return pd.concat([panel, ordered_ohe], axis=1)


def build_full_cleaned_dataset(
    raw_df: pd.DataFrame,
    features_cfg: FeaturesConfig | None = None,
    split_cfg: SplitConfig | None = None,
) -> pd.DataFrame:
    """Builds the complete 43,800-hour leakage-free cleaned dataset ready for CSV export.

    Applies sensor anomaly corrections, deterministic feature engineering, chronological
    splitting, causal imputation (linear inside Train, forward-fill inside Validation/Test),
    and one-hot wind-direction encoding, returning all 19 model features plus ``split``,
    ``is_observed``, and ``gap_length`` with zero missing values.

    Args:
        raw_df: Raw DataFrame loaded from the PRSA CSV dataset.
        features_cfg: Optional feature schema configuration.
        split_cfg: Optional chronological split configuration.

    Returns:
        Cleaned DataFrame indexed by ``datetime`` with 22 columns and 0 ``NaN`` values.
    """
    f_cfg = features_cfg or FeaturesConfig()
    s_cfg = split_cfg or SplitConfig()

    cleaned = clean_raw_sensor_frame(raw_df, features_cfg=f_cfg, active_start_dt=s_cfg.active_start_dt)
    engineered = engineer_deterministic_features(cleaned)
    tr_raw, va_raw, te_raw = split_chronologically(engineered, split_cfg=s_cfg)
    tr_imp, va_imp, te_imp = impute_pm25_causally(tr_raw, va_raw, te_raw, target_col=f_cfg.target_col)

    tr_imp["split"] = "train"
    va_imp["split"] = "validation"
    te_imp["split"] = "test"

    panel = build_timesfm_causal_panel(
        pd.concat([tr_imp, va_imp, te_imp], axis=0),
        cbwd_categories=f_cfg.cbwd_categories,
    )

    ohe_cols = [f"cbwd_{c}" for c in f_cfg.cbwd_categories]
    ordered_cols = [*f_cfg.numeric_base_cols, *ohe_cols, "split", "is_observed", "gap_length"]
    export_df = panel[ordered_cols].copy()

    # Round derived floating-point columns cleanly without losing precision
    for col in ["pm2.5", "DEWP", "TEMP", "PRES", "temp_dewp_spread", "wind_speed"]:
        export_df[col] = export_df[col].round(2)
    for col in ["Iws_log", "hour_sin", "hour_cos", "month_sin", "month_cos"]:
        export_df[col] = export_df[col].round(6)

    export_df.index.name = "datetime"
    return export_df


def prepare_timesfm_rolling_queries(
    panel: pd.DataFrame,
    split_start_dt: str,
    split_end_dt: str,
    context_len: int = 512,
    horizon: int = 1,
    include_covariates: bool = False,
    features_cfg: FeaturesConfig | None = None,
) -> TimesFMRollingQueries:
    """Creates causal rolling-context windows of length ``context_len`` for TimesFM v3.0.

    When ``horizon > 1`` (e.g. ``horizon=6``), trims the final ``horizon - 1`` timestamps of the
    split independently so neither multi-step targets nor deterministic future calendar covariates
    ``[t - context_len .. t + horizon - 1]`` ever cross into the next chronological split/year
    (producing ``8,755`` windows for full 8,760-hour Validation and Test years).

    Args:
        panel: Continuous causal panel produced by ``build_timesfm_causal_panel``.
        split_start_dt: Start timestamp of the evaluation split.
        split_end_dt: End timestamp of the evaluation split.
        context_len: Historical context window length ending strictly at ``t - 1``.
        horizon: Forecast horizon length (default ``1`` hour; set ``6`` for ``t..t+5``).
        include_covariates: Whether to populate strict-causal past-only weather ``(12, context_len)``
            and deterministic past-future calendar covariates ``(4, context_len + horizon)``.
        features_cfg: Optional feature schema configuration.

    Returns:
        Immutable ``TimesFMRollingQueries`` bundle.

    Raises:
        ValueError: If ``horizon < 1``, ``context_len < 1``, or split bounds lack required history.
    """
    if context_len < 1:
        raise ValueError(f"context_len must be >= 1, got {context_len}.")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}.")

    cfg = features_cfg or FeaturesConfig()
    mask = (panel.index >= split_start_dt) & (panel.index <= split_end_dt)
    target_indices = np.flatnonzero(mask)
    if len(target_indices) == 0:
        raise ValueError(f"No timestamps found between {split_start_dt} and {split_end_dt}.")

    tail_trim = horizon - 1
    if tail_trim > 0:
        if len(target_indices) <= tail_trim:
            raise ValueError(
                f"Split between {split_start_dt} and {split_end_dt} has only {len(target_indices)} rows, "
                f"not enough for horizon={horizon}."
            )
        target_indices = target_indices[:-tail_trim]

    if int(target_indices[0]) < context_len:
        raise ValueError(f"First target index ({target_indices[0]}) is smaller than context_len ({context_len}).")
    if int(target_indices[-1]) + horizon > len(panel):
        raise ValueError(
            f"Last target index ({target_indices[-1]}) + horizon ({horizon}) exceeds panel length ({len(panel)})."
        )

    pm25_series = panel[cfg.target_col].to_numpy(dtype=np.float32)
    contexts: list[np.ndarray] = []
    po_list: list[np.ndarray] | None = [] if include_covariates else None
    pf_list: list[np.ndarray] | None = [] if include_covariates else None

    po_matrix = panel[cfg.timesfm_past_only_cov_cols].to_numpy(dtype=np.float32).T if include_covariates else None
    pf_matrix = panel[cfg.timesfm_past_future_cov_cols].to_numpy(dtype=np.float32).T if include_covariates else None

    for idx in target_indices:
        start = int(idx) - context_len
        end = int(idx)
        contexts.append(pm25_series[start:end])
        if (
            include_covariates
            and po_list is not None
            and pf_list is not None
            and po_matrix is not None
            and pf_matrix is not None
        ):
            po_list.append(po_matrix[:, start:end])
            pf_list.append(pf_matrix[:, start : end + horizon])

    return TimesFMRollingQueries(
        timestamps=pd.DatetimeIndex(panel.index[target_indices]),
        contexts=contexts,
        past_only_covariates=po_list,
        past_future_covariates=pf_list,
    )


def extract_timesfm_h6_arrays(
    frame: pd.DataFrame,
    expected_timestamps: pd.DatetimeIndex | None = None,
    horizon: int = 6,
) -> TimesFMH6ForecastArrays:
    """Validates and extracts ``(N, horizon)`` point and quantile arrays from a TimesFM H=6 Parquet DataFrame.

    Args:
        frame: DataFrame loaded from a Colab-generated ``artifacts/h6/timesfm3_*_h6_*.parquet`` file.
        expected_timestamps: Optional ``DatetimeIndex`` to verify exact 1-to-1 timestamp alignment.
        horizon: Expected multi-horizon step count (default ``6``).

    Returns:
        Validated ``TimesFMH6ForecastArrays`` with non-negative ``float32`` matrices of shape ``(N, horizon)``.

    Raises:
        ValueError: If required columns are missing, NaNs are present, or shapes/timestamps do not match.
    """
    pred_cols = [f"y_pred_h{step}" for step in range(1, horizon + 1)]
    q10_cols = [f"q10_h{step}" for step in range(1, horizon + 1)]
    q90_cols = [f"q90_h{step}" for step in range(1, horizon + 1)]
    q50_cols = [f"q50_h{step}" for step in range(1, horizon + 1)]

    missing = [c for c in (*pred_cols, *q10_cols, *q90_cols) if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing required TimesFM H={horizon} columns: {missing}")

    ts = pd.DatetimeIndex(frame.index)
    if expected_timestamps is not None:
        exp_ts = pd.DatetimeIndex(expected_timestamps)
        if len(ts) != len(exp_ts) or not (ts == exp_ts).all():
            raise ValueError(
                f"TimesFM H={horizon} timestamps mismatch: got {len(ts)} rows ({ts.min()}..{ts.max()}), "
                f"expected {len(exp_ts)} rows ({exp_ts.min()}..{exp_ts.max()})."
            )

    y_pred = np.clip(frame[pred_cols].to_numpy(dtype=np.float32), 0.0, None)
    q10 = np.clip(frame[q10_cols].to_numpy(dtype=np.float32), 0.0, None)
    q90 = np.clip(frame[q90_cols].to_numpy(dtype=np.float32), 0.0, None)
    q50 = (
        np.clip(frame[q50_cols].to_numpy(dtype=np.float32), 0.0, None)
        if all(c in frame.columns for c in q50_cols)
        else None
    )

    if np.isnan(y_pred).any() or np.isnan(q10).any() or np.isnan(q90).any():
        raise ValueError(f"TimesFM H={horizon} Parquet contains NaN values in point or quantile forecasts.")

    infer_sec = float(frame["inference_seconds"].iloc[0]) if "inference_seconds" in frame.columns else 0.0
    return TimesFMH6ForecastArrays(
        timestamps=ts,
        y_pred=y_pred,
        q10=q10,
        q90=q90,
        q50=q50,
        inference_seconds=infer_sec,
    )


def build_blind_calendar_features(timestamps: pd.DatetimeIndex) -> pd.DataFrame:
    """Constructs pure calendar/cyclical features requiring zero future or Test sensor data.

    Uses only deterministic timestamp encodings (diurnal, weekly, monthly, and 1st/2nd annual
    harmonics) so blind models trained strictly on Train (2010–2012) can forecast any future
    date and hour without reading a single Test sensor observation.

    Args:
        timestamps: Target ``DatetimeIndex`` to encode.

    Returns:
        DataFrame with 10 deterministic float32 cyclical calendar features indexed by ``timestamps``.
    """
    idx = pd.DatetimeIndex(timestamps)
    hour = idx.hour.to_numpy(dtype=np.float64)
    day_of_year = idx.day_of_year.to_numpy(dtype=np.float64)
    day_of_week = idx.day_of_week.to_numpy(dtype=np.float64)
    month = idx.month.to_numpy(dtype=np.float64)

    return pd.DataFrame(
        {
            "hour_sin": np.sin(2.0 * np.pi * hour / 24.0),
            "hour_cos": np.cos(2.0 * np.pi * hour / 24.0),
            "doy_sin1": np.sin(2.0 * np.pi * day_of_year / 365.25),
            "doy_cos1": np.cos(2.0 * np.pi * day_of_year / 365.25),
            "doy_sin2": np.sin(4.0 * np.pi * day_of_year / 365.25),
            "doy_cos2": np.cos(4.0 * np.pi * day_of_year / 365.25),
            "dow_sin": np.sin(2.0 * np.pi * day_of_week / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * day_of_week / 7.0),
            "month_sin": np.sin(2.0 * np.pi * (month - 1.0) / 12.0),
            "month_cos": np.cos(2.0 * np.pi * (month - 1.0) / 12.0),
        },
        index=idx,
        dtype=np.float32,
    )
