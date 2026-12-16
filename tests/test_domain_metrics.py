"""Unit tests for pure domain metrics, EPA categorization, and date-range diagnostics."""

import numpy as np
import pandas as pd
import pytest

from beijing_pm25.domain.metrics import (
    build_per_horizon_metrics_json_payload,
    compute_forecast_metrics,
    diagnose_date_range,
    evaluate_multi_horizon_forecasts,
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


def test_evaluate_multi_horizon_forecasts_filters_per_step_and_builds_json() -> None:
    """Per-horizon evaluation must exclude eval_mask[:, k]==False and compute both H+1..H+6 and aggregate."""
    y_true = np.array(
        [
            [50.0, 60.0, 180.0, 200.0, 250.0, 300.0],
            [999.0, 80.0, 160.0, 140.0, 100.0, 90.0],
            [40.0, 70.0, 120.0, 190.0, 210.0, 220.0],
        ],
        dtype=np.float64,
    )
    eval_mask = np.ones_like(y_true, dtype=bool)
    eval_mask[1, 0] = False  # Masked 999.0 at H+1 must be ignored

    naive = np.tile(np.array([[40.0], [70.0], [30.0]]), (1, 6))
    pred_good = y_true.copy()
    pred_good[:, 0] += 5.0
    pred_good[1, 0] = 0.0  # Huge error on masked cell -> must NOT affect H+1 MAE (= 5.0)
    pred_good[:, 5] += 15.0

    agg_df, per_h_df, epa_df = evaluate_multi_horizon_forecasts(
        y_true_raw=y_true,
        preds_dict={"Naive Persistence": naive, "ModelA": pred_good},
        eval_mask=eval_mask,
        naive_pred_raw=naive,
    )

    assert set(agg_df.index) == {"Naive Persistence", "ModelA"}
    assert len(per_h_df) == 12  # 2 models x 6 horizons
    model_a_h1 = per_h_df.loc[(per_h_df["Model"] == "ModelA") & (per_h_df["Horizon"] == "H+1")].iloc[0]
    assert int(model_a_h1["Observed"]) == 2
    assert float(model_a_h1["MAE (µg/m3)"]) == 5.0
    assert "6-Class EPA Acc (%)" in per_h_df.columns
    assert "Alarm >150 F1 (%)" in per_h_df.columns
    assert "ModelA" in epa_df.index

    payload = build_per_horizon_metrics_json_payload(agg_df, per_h_df, epa_df, horizon=6)
    assert payload["horizon"] == 6
    assert len(payload["per_horizon"]["ModelA"]) == 6
    assert payload["per_horizon"]["ModelA"][0]["Horizon"] == "H+1"
    assert payload["per_horizon"]["ModelA"][5]["Horizon"] == "H+6"
