"""Unit tests for pure domain feature engineering, causal imputation, and windowing."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MinMaxScaler

from beijing_pm25.domain.features import (
    build_hourly_preprocessor,
    build_supervised_windows,
    build_train_clean_mask,
    clean_raw_sensor_frame,
    engineer_deterministic_features,
    impute_pm25_causally,
    inverse_log_pm25,
    inverse_pm25,
)


def _make_synthetic_raw_df() -> pd.DataFrame:
    """Creates a compact continuous 72-hour synthetic PRSA DataFrame across 2010-01-01..03."""
    dts = pd.date_range("2010-01-01 00:00:00", periods=72, freq="h")
    n = len(dts)
    pm25 = np.full(n, 80.0)
    pm25[:24] = np.nan  # First day 100% missing
    pm25[30] = 0.0  # Unphysical zero reading -> should become NaN
    pm25[35] = np.nan  # Missing gap

    dewp = np.full(n, -5.0)
    temp = np.full(n, 2.0)
    dewp[28] = 15.0  # Physical anomaly DEWP > TEMP -> must be clipped to TEMP (10.0)
    temp[28] = 10.0

    cbwd = ["NW" if (i // 4) % 2 == 0 else "SE" for i in range(n)]
    iws = [float(((i % 4) + 1) * 2.0) for i in range(n)]

    return pd.DataFrame(
        {
            "No": np.arange(1, n + 1),
            "year": dts.year,
            "month": dts.month,
            "day": dts.day,
            "hour": dts.hour,
            "pm2.5": pm25,
            "DEWP": dewp,
            "TEMP": temp,
            "PRES": np.full(n, 1018.0),
            "cbwd": cbwd,
            "Iws": iws,
            "Is": np.zeros(n, dtype=int),
            "Ir": np.array([1 if i == 40 else 0 for i in range(n)], dtype=int),
        }
    )


def test_clean_and_engineer_features() -> None:
    """Cleaning must drop 2010-01-01, fix DEWP>TEMP, flag pm2.5==0 as NaN, and add 9 features."""
    raw = _make_synthetic_raw_df()
    cleaned = clean_raw_sensor_frame(raw, active_start_dt="2010-01-02 00:00:00")

    assert len(cleaned) == 48
    assert "No" not in cleaned.columns
    assert float(cleaned.loc["2010-01-02 04:00:00", "DEWP"]) == 10.0
    assert not bool(cleaned.loc["2010-01-02 06:00:00", "is_observed"])

    feat = engineer_deterministic_features(cleaned)
    for col in [
        "wind_speed",
        "Iws_log",
        "temp_dewp_spread",
        "is_snow",
        "is_rain",
        "hour_sin",
        "hour_cos",
        "month_sin",
        "month_cos",
    ]:
        assert col in feat.columns
    assert (feat["wind_speed"] >= 0.0).all()


def test_causal_imputation_prevents_future_leakage_in_test() -> None:
    """Validation and Test imputation must strictly forward-fill without peeking at future hours."""
    idx = pd.date_range("2010-01-02 00:00:00", periods=9, freq="h")
    tr = pd.DataFrame({"pm2.5": [50.0, np.nan, 70.0]}, index=idx[:3])
    va = pd.DataFrame({"pm2.5": [100.0, np.nan, 300.0]}, index=idx[3:6])
    te = pd.DataFrame({"pm2.5": [np.nan, 40.0, np.nan]}, index=idx[6:9])

    tr_i, va_i, te_i = impute_pm25_causally(tr, va, te)
    # Train uses linear interpolation: midpoint between 50 and 70 is 60
    assert float(tr_i["pm2.5"].iloc[1]) == 60.0
    # Validation must use causal ffill: 100.0 (NOT 200.0 from future 300.0!)
    assert float(va_i["pm2.5"].iloc[1]) == 100.0
    # Test first NaN inherits last Val value (300.0), last NaN inherits 40.0
    assert float(te_i["pm2.5"].iloc[0]) == 300.0
    assert float(te_i["pm2.5"].iloc[2]) == 40.0


def test_preprocessor_and_serving_feature_boundary() -> None:
    """ColumnTransformer must output 19 features and windows must produce 456 lag columns."""
    raw = _make_synthetic_raw_df()
    feat = engineer_deterministic_features(clean_raw_sensor_frame(raw))
    tr_i, _, _ = impute_pm25_causally(feat, feat.iloc[:0], feat.iloc[:0])

    pre = build_hourly_preprocessor()
    base_cols = [c for c in tr_i.columns if c not in ("Iws", "is_observed", "gap_length")]
    scaled_df = pd.DataFrame(pre.fit_transform(tr_i[base_cols]))
    assert scaled_df.shape[1] == 19

    y_dummy = np.linspace(0.0, 1.0, len(tr_i))
    pkg = build_supervised_windows(scaled_df, y_dummy, y_dummy, tr_i, lookback=24)
    assert pkg.X_df.shape == (24, 456)
    assert pkg.y_raw.shape == (24,)
    assert pkg.y_scaled.shape == (24,)
    assert pkg.is_observed.shape == (24,)
    assert pkg.y_naive_raw.shape == (24,)
    assert "pm2.5" not in pkg.X_df.columns
    assert "pm2.5_lag01h" in pkg.X_df.columns
    assert "pm2.5_lag24h" in pkg.X_df.columns


def test_build_supervised_windows_h6_anti_leakage_and_year_boundary() -> None:
    """H=6 windows must yield (N, 6) targets, trim 5 tail hours per split, and preserve causal boundary."""
    # Construct two adjacent splits crossing New Year's Eve (2012-12-30..2012-12-31 and 2013-01-01..2013-01-02)
    dts_tr = pd.date_range("2012-12-30 00:00:00", "2012-12-31 23:00:00", freq="h")  # 48 hours
    dts_va = pd.date_range("2013-01-01 00:00:00", "2013-01-02 23:00:00", freq="h")  # 48 hours

    def _make_split(dts: pd.DatetimeIndex, offset: float) -> pd.DataFrame:
        n = len(dts)
        return pd.DataFrame(
            {
                "pm2.5": offset + np.arange(n, dtype=np.float32),
                "DEWP": np.full(n, -5.0),
                "TEMP": np.full(n, 2.0),
                "PRES": np.full(n, 1018.0),
                "cbwd": ["NW"] * n,
                "Iws": np.full(n, 4.0),
                "Is": np.zeros(n, dtype=float),
                "Ir": np.zeros(n, dtype=float),
                "is_observed": np.ones(n, dtype=bool),
                "gap_length": np.zeros(n, dtype=np.int32),
            },
            index=dts,
        )

    tr_imp = engineer_deterministic_features(_make_split(dts_tr, 10.0))
    va_imp = engineer_deterministic_features(_make_split(dts_va, 100.0))
    # Mark a single sensor dropout in Train to verify 2D is_observed propagation
    tr_imp.loc["2012-12-31 05:00:00", "is_observed"] = False
    va_imp.loc["2013-01-01 03:00:00", "is_observed"] = False

    pre = build_hourly_preprocessor()
    base_cols = [c for c in tr_imp.columns if c not in ("Iws", "is_observed", "gap_length")]
    x_tr_h = pd.DataFrame(pre.fit_transform(tr_imp[base_cols]))
    x_va_h = pd.DataFrame(pre.transform(va_imp[base_cols]))

    target_scaler = MinMaxScaler(feature_range=(0, 1))
    target_log_scaler = MinMaxScaler(feature_range=(0, 1))
    y_tr_sc = target_scaler.fit_transform(tr_imp[["pm2.5"]]).ravel()
    y_va_sc = target_scaler.transform(va_imp[["pm2.5"]]).ravel()
    y_tr_lg = target_log_scaler.fit_transform(np.log1p(tr_imp[["pm2.5"]])).ravel()
    y_va_lg = target_log_scaler.transform(np.log1p(va_imp[["pm2.5"]])).ravel()

    train_h6 = build_supervised_windows(x_tr_h, y_tr_sc, y_tr_lg, tr_imp, lookback=24, horizon=6)
    val_h6 = build_supervised_windows(
        x_va_h,
        y_va_sc,
        y_va_lg,
        va_imp,
        lookback=24,
        horizon=6,
        prev_scaled_frame=x_tr_h,
        prev_meta_frame=tr_imp,
    )

    # Train: 48 - 24 (lookback) - 5 (horizon - 1) = 19 windows; last origin is 2012-12-31 18:00
    assert train_h6.X_df.shape == (19, 456)
    assert train_h6.y_raw.shape == (19, 6)
    assert train_h6.y_scaled.shape == (19, 6)
    assert train_h6.y_log_scaled.shape == (19, 6)
    assert train_h6.is_observed.shape == (19, 6)
    assert train_h6.y_naive_raw.shape == (19, 6)
    assert train_h6.timestamps[-1] == pd.Timestamp("2012-12-31 18:00:00")
    assert (train_h6.timestamps + pd.Timedelta(hours=5)).max() == pd.Timestamp("2012-12-31 23:00:00")
    assert "pm2.5" not in train_h6.X_df.columns
    assert int(train_h6.X_df.isna().sum().sum()) == 0

    # Val: 48 - 5 (horizon - 1) = 43 windows; first origin is 2013-01-01 00:00 using Train's last 24h
    assert val_h6.X_df.shape == (43, 456)
    assert val_h6.y_raw.shape == (43, 6)
    assert val_h6.is_observed.shape == (43, 6)
    assert val_h6.timestamps[0] == pd.Timestamp("2013-01-01 00:00:00")
    assert val_h6.timestamps[-1] == pd.Timestamp("2013-01-02 18:00:00")
    assert ((val_h6.timestamps + pd.Timedelta(hours=5)).year == 2013).all()

    # Exact target alignment: row 0 of Val predicts [100, 101, 102, 103, 104, 105] with naive = last Train pm2.5 (57.0)
    np.testing.assert_allclose(val_h6.y_raw[0], np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0], dtype=np.float32))
    np.testing.assert_allclose(val_h6.y_naive_raw[0], np.full(6, 57.0, dtype=np.float32))
    # Dropout at 2013-01-01 03:00 appears at horizon step index 3 for origin 00:00
    assert val_h6.is_observed[0].tolist() == [True, True, True, False, True, True]

    # Clean Train mask filters out any window where any of the 6 target steps is unobserved
    clean_mask_h6 = build_train_clean_mask(train_h6.is_observed, train_h6.max_window_gap, max_allowed_train_gap=24)
    assert clean_mask_h6.shape == (19,)
    # 2012-12-31 05:00 affects origins 00:00..05:00 (indices 0..5) -> 6 windows excluded -> 13 clean windows
    assert int(clean_mask_h6.sum()) == 13
    assert bool(train_h6.is_observed[clean_mask_h6].all())

    # inverse_pm25 and inverse_log_pm25 must preserve both 1D (N,) and 2D (N, 6) shapes
    inv_1d = inverse_pm25(train_h6.y_scaled[:, 0], target_scaler)
    inv_2d = inverse_pm25(train_h6.y_scaled, target_scaler)
    inv_log_2d = inverse_log_pm25(train_h6.y_log_scaled, target_log_scaler)
    assert inv_1d.shape == (19,)
    assert inv_2d.shape == (19, 6)
    assert inv_log_2d.shape == (19, 6)
    np.testing.assert_allclose(inv_1d, train_h6.y_raw[:, 0], atol=1e-4)
    np.testing.assert_allclose(inv_2d, train_h6.y_raw, atol=1e-4)
    np.testing.assert_allclose(inv_log_2d, train_h6.y_raw, atol=1e-3)


def test_build_supervised_windows_validates_horizon_and_length() -> None:
    """Invalid horizon or too-short frame must raise ValueError cleanly."""
    raw = _make_synthetic_raw_df()
    feat = engineer_deterministic_features(clean_raw_sensor_frame(raw))
    tr_i, _, _ = impute_pm25_causally(feat, feat.iloc[:0], feat.iloc[:0])
    pre = build_hourly_preprocessor()
    base_cols = [c for c in tr_i.columns if c not in ("Iws", "is_observed", "gap_length")]
    scaled_df = pd.DataFrame(pre.fit_transform(tr_i[base_cols]))
    y_dummy = np.linspace(0.0, 1.0, len(tr_i))

    with pytest.raises(ValueError, match="horizon"):
        build_supervised_windows(scaled_df, y_dummy, y_dummy, tr_i, lookback=24, horizon=0)

    with pytest.raises(ValueError, match="Not enough rows"):
        build_supervised_windows(
            scaled_df.iloc[:25], y_dummy[:25], y_dummy[:25], tr_i.iloc[:25], lookback=24, horizon=6
        )
