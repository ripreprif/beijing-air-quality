"""Unit tests for pure domain feature engineering, causal imputation, and windowing."""

import numpy as np
import pandas as pd

from beijing_pm25.domain.features import (
    build_hourly_preprocessor,
    build_supervised_windows,
    clean_raw_sensor_frame,
    engineer_deterministic_features,
    impute_pm25_causally,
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
    assert "pm2.5" not in pkg.X_df.columns
    assert "pm2.5_lag01h" in pkg.X_df.columns
    assert "pm2.5_lag24h" in pkg.X_df.columns
