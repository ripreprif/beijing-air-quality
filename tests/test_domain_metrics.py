"""Unit tests for pure domain metrics, EPA categorization, and date-range diagnostics."""

import numpy as np
import pandas as pd
import pytest

from beijing_pm25.domain.metrics import (
    compute_forecast_metrics,
    diagnose_date_range,
    normalize_test_date_bounds,
)
from beijing_pm25.domain.models import classify_epa_category, is_unhealthy_alert


def test_compute_forecast_metrics_ignores_unobserved_hours() -> None:
    """Imputed hours (eval_mask=False) must be completely excluded from MAE and RMSE."""
    y_true = np.array([100.0, 999.0, 200.0])
    y_pred = np.array([110.0, 0.0, 190.0])
    y_naive = np.array([120.0, 0.0, 180.0])
    mask = np.array([True, False, True])

    metrics = compute_forecast_metrics(y_true, y_pred, mask, naive_pred_raw=y_naive)
    assert metrics["MAE (µg/m3)"] == 10.0
    assert metrics["Skill_vs_Naive (%)"] == 50.0


def test_epa_classification_and_alert_flag() -> None:
    """EPA thresholds must classify concentrations into the 6 revised US EPA tiers."""
    assert classify_epa_category(5.0) == "1. Baik"
    assert classify_epa_category(160.0) == "5. Sangat Tidak Sehat"
    assert classify_epa_category(350.0) == "6. Berbahaya"
    assert not is_unhealthy_alert(150.0)
    assert is_unhealthy_alert(150.1)


def test_normalize_test_date_bounds_and_diagnosis() -> None:
    """Date normalization must expand YYYY-MM-DD to 00:00..23:00 and reject out-of-2014 dates."""
    s_ts, e_ts = normalize_test_date_bounds("2014-10-07", "2014-10-12")
    assert s_ts == pd.Timestamp("2014-10-07 00:00:00")
    assert e_ts == pd.Timestamp("2014-10-12 23:00:00")

    with pytest.raises(ValueError):
        normalize_test_date_bounds("2013-12-31", "2014-01-02")

    board = pd.DataFrame(
        {"MAE (µg/m3)": [15.7, 17.2], "RMSE (µg/m3)": [25.3, 27.6]},
        index=["TimesFM v3.0 (Zero-Shot)", "HistGradientBoosting"],
    )
    diag = diagnose_date_range(
        s_ts,
        e_ts,
        y_true_raw=np.array([120.0, 520.0, 480.0]),
        naive_pred_raw=np.array([110.0, 500.0, 490.0]),
        eval_mask=np.array([True, True, True]),
        range_leaderboard=board,
    )
    assert diag.mae_winner == "TimesFM v3.0 (Zero-Shot)"
    assert diag.max_pm25 == 520.0
