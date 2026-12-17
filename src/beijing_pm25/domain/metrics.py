"""Pure forecast evaluation metrics, EPA alert scoring, and regime diagnostics."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
)

from beijing_pm25.config import EpaConfig


@dataclass(frozen=True)
class RangeDiagnosis:
    """Immutable diagnostic summary explaining model performance on a selected date range.

    Attributes:
        start_ts: Inclusive start timestamp.
        end_ts: Inclusive end timestamp.
        observed_hours: Count of genuine sensor hours inside the range.
        mean_pm25: Mean observed PM2.5 in ``µg/m³``.
        max_pm25: Peak observed PM2.5 in ``µg/m³``.
        rapid_jump_hours: Count of hours with ``|y_t - y_{t-1}| > 30 µg/m³``.
        mae_winner: Name of the model achieving lowest MAE in this range.
        rmse_winner: Name of the model achieving lowest RMSE in this range.
        explanation: Plain-language Indonesian explanation of the regime and winner.
    """

    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    observed_hours: int
    mean_pm25: float
    max_pm25: float
    rapid_jump_hours: int
    mae_winner: str
    rmse_winner: str
    explanation: str


def compute_forecast_metrics(
    y_true_raw: np.ndarray,
    y_pred_raw: np.ndarray,
    eval_mask: np.ndarray,
    naive_pred_raw: np.ndarray | None = None,
    unhealthy_threshold: float = 150.0,
) -> dict[str, float]:
    """Computes regression and EPA early-warning accuracy metrics strictly on observed hours.

    Args:
        y_true_raw: Ground-truth PM2.5 array in ``µg/m³``.
        y_pred_raw: Predicted PM2.5 array in ``µg/m³``.
        eval_mask: Boolean mask selecting genuine sensor readings (``is_observed == True``).
        naive_pred_raw: Optional naive persistence predictions for ``Skill_vs_Naive (%)``.
        unhealthy_threshold: Public warning threshold in ``µg/m³`` (default ``150.0``).

    Returns:
        Dictionary of rounded evaluation metrics.

    Raises:
        ValueError: If ``eval_mask`` contains zero observed timestamps.
    """
    mask = np.asarray(eval_mask, dtype=bool)
    if int(mask.sum()) == 0:
        raise ValueError("eval_mask contains zero genuine sensor observations.")

    yt = np.asarray(y_true_raw, dtype=np.float64)[mask]
    yp = np.clip(np.asarray(y_pred_raw, dtype=np.float64)[mask], a_min=0.0, a_max=None)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    medae = float(median_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp)) if len(yt) > 1 else 0.0
    smape = float(np.mean(2.0 * np.abs(yt - yp) / (np.abs(yt) + np.abs(yp) + 1e-8)) * 100.0)

    actual_alert = yt > unhealthy_threshold
    pred_alert = yp > unhealthy_threshold
    alert_acc = float(accuracy_score(actual_alert, pred_alert) * 100.0)
    alert_f1 = float(f1_score(actual_alert, pred_alert, zero_division=0) * 100.0)

    metrics: dict[str, float] = {
        "MAE (µg/m3)": round(mae, 3),
        "RMSE (µg/m3)": round(rmse, 3),
        "MedAE (µg/m3)": round(medae, 3),
        "R2": round(r2, 4),
        "sMAPE (%)": round(smape, 2),
        "Alert_Acc_>150 (%)": round(alert_acc, 2),
        "Alert_F1_>150 (%)": round(alert_f1, 2),
    }

    if naive_pred_raw is not None:
        yn = np.asarray(naive_pred_raw, dtype=np.float64)[mask]
        naive_mae = float(mean_absolute_error(yt, yn))
        skill = (1.0 - mae / naive_mae) * 100.0 if naive_mae > 0 else 0.0
        metrics["Skill_vs_Naive (%)"] = round(skill, 2)

    return metrics


def evaluate_epa_air_quality_alerts(
    y_true_raw: np.ndarray,
    preds_dict: dict[str, np.ndarray],
    eval_mask: np.ndarray,
    epa_cfg: EpaConfig | None = None,
) -> pd.DataFrame:
    """Evaluates 6-class US EPA category accuracy and binary ``>150 µg/m³`` warning metrics.

    Args:
        y_true_raw: Ground-truth PM2.5 array in ``µg/m³``.
        preds_dict: Mapping from model name to predicted PM2.5 array in ``µg/m³``.
        eval_mask: Boolean mask selecting genuine sensor readings.
        epa_cfg: Optional EPA category configuration.

    Returns:
        DataFrame indexed by ``Model`` sorted by 6-class EPA accuracy descending.
    """
    cfg = epa_cfg or EpaConfig()
    mask = np.asarray(eval_mask, dtype=bool)
    yt = np.asarray(y_true_raw, dtype=np.float64)[mask]
    true_cat = pd.cut(yt, bins=cfg.bins, labels=cfg.labels).astype(str)
    true_high = yt > cfg.unhealthy_threshold

    rows: list[dict[str, float | str]] = []
    for name, pred_arr in preds_dict.items():
        if name == "DummyMean":
            continue
        yp = np.clip(np.asarray(pred_arr, dtype=np.float64)[mask], 0.0, None)
        pred_cat = pd.cut(yp, bins=cfg.bins, labels=cfg.labels).astype(str)
        pred_high = yp > cfg.unhealthy_threshold

        rows.append(
            {
                "Model": name,
                "6-Class EPA Acc (%)": round(float(accuracy_score(true_cat, pred_cat) * 100.0), 2),
                "6-Class Balanced Acc (%)": round(float(balanced_accuracy_score(true_cat, pred_cat) * 100.0), 2),
                "Alarm >150 Acc (%)": round(float(accuracy_score(true_high, pred_high) * 100.0), 2),
                "Alarm >150 Precision (%)": round(
                    float(precision_score(true_high, pred_high, zero_division=0) * 100.0), 2
                ),
                "Alarm >150 Recall (%)": round(float(recall_score(true_high, pred_high, zero_division=0) * 100.0), 2),
                "Alarm >150 F1 (%)": round(float(f1_score(true_high, pred_high, zero_division=0) * 100.0), 2),
            }
        )

    return pd.DataFrame(rows).set_index("Model").sort_values("6-Class EPA Acc (%)", ascending=False)


def evaluate_multi_horizon_forecasts(
    y_true_raw: np.ndarray,
    preds_dict: dict[str, np.ndarray],
    eval_mask: np.ndarray,
    naive_pred_raw: np.ndarray | None = None,
    epa_cfg: EpaConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluates multi-horizon ``(N, H)`` forecasts at both per-horizon (``H+1..H+H``) and aggregate levels.

    Filters every horizon step ``k`` strictly on ``eval_mask[:, k] == True`` so forward-filled sensor
    gaps are never scored. Computes regression metrics (MAE, RMSE, MedAE, R², sMAPE, Skill vs Naive)
    and EPA early-warning classification metrics (6-Class Acc, Balanced Acc, Alarm >150 Acc/P/R/F1).

    Args:
        y_true_raw: Ground-truth PM2.5 matrix of shape ``(N, H)`` in ``µg/m³``.
        preds_dict: Mapping from model name to predicted PM2.5 matrix of shape ``(N, H)``.
        eval_mask: Boolean observation mask of shape ``(N, H)`` (``is_observed_h6``).
        naive_pred_raw: Optional Naive Persistence matrix ``(N, H)`` for ``Skill_vs_Naive (%)``.
        epa_cfg: Optional EPA threshold and bin configuration.

    Returns:
        Tuple of ``(aggregate_df, per_horizon_df, epa_aggregate_df)``.

    Raises:
        ValueError: If input arrays are not 2D or have mismatched shapes.
    """
    cfg = epa_cfg or EpaConfig()
    yt_2d = np.asarray(y_true_raw, dtype=np.float64)
    mask_2d = np.asarray(eval_mask, dtype=bool)
    if yt_2d.ndim != 2 or mask_2d.shape != yt_2d.shape:
        raise ValueError(f"Expected matching 2D (N, H) arrays, got y_true={yt_2d.shape}, eval_mask={mask_2d.shape}.")

    horizon = yt_2d.shape[1]
    naive_2d = np.asarray(naive_pred_raw, dtype=np.float64) if naive_pred_raw is not None else None
    if naive_2d is not None and naive_2d.shape != yt_2d.shape:
        raise ValueError(f"naive_pred_raw shape {naive_2d.shape} does not match y_true {yt_2d.shape}.")

    agg_rows: list[dict[str, float | str]] = []
    per_h_rows: list[dict[str, float | int | str]] = []

    for model_name, raw_pred in preds_dict.items():
        yp_2d = np.asarray(raw_pred, dtype=np.float64)
        if yp_2d.shape != yt_2d.shape:
            raise ValueError(f"Prediction shape for {model_name} ({yp_2d.shape}) != y_true ({yt_2d.shape}).")

        # 1. Aggregate across all observed (i, k) cells in the (N, H) matrix
        agg_reg = compute_forecast_metrics(
            yt_2d,
            yp_2d,
            mask_2d,
            naive_pred_raw=naive_2d,
            unhealthy_threshold=cfg.unhealthy_threshold,
        )
        yt_all = yt_2d[mask_2d]
        yp_all = np.clip(yp_2d[mask_2d], 0.0, None)
        true_cat_all = pd.cut(yt_all, bins=cfg.bins, labels=cfg.labels).astype(str)
        pred_cat_all = pd.cut(yp_all, bins=cfg.bins, labels=cfg.labels).astype(str)
        agg_epa_acc = round(float(accuracy_score(true_cat_all, pred_cat_all) * 100.0), 2)
        agg_rows.append({"Model": model_name, **agg_reg, "6-Class EPA Acc (%)": agg_epa_acc})

        # 2. Per-horizon evaluation (H+1 .. H+H) filtered strictly on is_observed[:, k] == True
        for step_idx in range(horizon):
            step_mask = mask_2d[:, step_idx]
            step_naive = naive_2d[:, step_idx] if naive_2d is not None else None
            reg_m = compute_forecast_metrics(
                yt_2d[:, step_idx],
                yp_2d[:, step_idx],
                step_mask,
                naive_pred_raw=step_naive,
                unhealthy_threshold=cfg.unhealthy_threshold,
            )
            yt_s = yt_2d[step_mask, step_idx]
            yp_s = np.clip(yp_2d[step_mask, step_idx], 0.0, None)
            true_cat_s = pd.cut(yt_s, bins=cfg.bins, labels=cfg.labels).astype(str)
            pred_cat_s = pd.cut(yp_s, bins=cfg.bins, labels=cfg.labels).astype(str)
            true_hi_s = yt_s > cfg.unhealthy_threshold
            pred_hi_s = yp_s > cfg.unhealthy_threshold

            per_h_rows.append(
                {
                    "Model": model_name,
                    "Horizon": f"H+{step_idx + 1}",
                    "Step": step_idx + 1,
                    "Observed": int(step_mask.sum()),
                    **reg_m,
                    "6-Class EPA Acc (%)": round(float(accuracy_score(true_cat_s, pred_cat_s) * 100.0), 2),
                    "6-Class Balanced Acc (%)": round(
                        float(balanced_accuracy_score(true_cat_s, pred_cat_s) * 100.0), 2
                    ),
                    "Alarm >150 Acc (%)": round(float(accuracy_score(true_hi_s, pred_hi_s) * 100.0), 2),
                    "Alarm >150 Precision (%)": round(
                        float(precision_score(true_hi_s, pred_hi_s, zero_division=0) * 100.0), 2
                    ),
                    "Alarm >150 Recall (%)": round(
                        float(recall_score(true_hi_s, pred_hi_s, zero_division=0) * 100.0), 2
                    ),
                    "Alarm >150 F1 (%)": round(float(f1_score(true_hi_s, pred_hi_s, zero_division=0) * 100.0), 2),
                }
            )

    aggregate_df = pd.DataFrame(agg_rows).set_index("Model").sort_values("MAE (µg/m3)", ascending=True)
    per_horizon_df = pd.DataFrame(per_h_rows)
    epa_aggregate_df = evaluate_epa_air_quality_alerts(yt_2d, preds_dict, mask_2d, epa_cfg=cfg)
    return aggregate_df, per_horizon_df, epa_aggregate_df


def build_per_horizon_metrics_json_payload(
    aggregate_df: pd.DataFrame,
    per_horizon_df: pd.DataFrame,
    epa_df: pd.DataFrame,
    horizon: int = 6,
) -> dict[str, Any]:
    """Serializes aggregate and per-horizon evaluation tables into a clean JSON-ready dict."""
    per_model: dict[str, list[dict[str, Any]]] = {}
    for model_name, grp in per_horizon_df.groupby("Model", sort=False):
        ordered = grp.sort_values("Step")
        per_model[str(model_name)] = ordered.drop(columns=["Model"]).to_dict(orient="records")

    return {
        "horizon": int(horizon),
        "models": [str(m) for m in aggregate_df.index],
        "aggregate": {str(m): row.to_dict() for m, row in aggregate_df.iterrows()},
        "epa_aggregate": {str(m): row.to_dict() for m, row in epa_df.iterrows()},
        "per_horizon": per_model,
    }


def normalize_test_date_bounds(
    start_date: str,
    end_date: str,
    test_start_dt: str = "2014-01-01 00:00:00",
    test_end_dt: str = "2014-12-31 23:00:00",
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Normalizes date strings (e.g. ``'2014-10-07'``) to full inclusive hourly bounds in 2014.

    Args:
        start_date: Inclusive start date or timestamp string.
        end_date: Inclusive end date or timestamp string.
        test_start_dt: Minimum allowed Test timestamp.
        test_end_dt: Maximum allowed Test timestamp.

    Returns:
        Tuple ``(start_timestamp, end_timestamp)``.

    Raises:
        ValueError: If start exceeds end or timestamps fall outside the Test boundary.
    """
    s_str = str(start_date).strip()
    e_str = str(end_date).strip()
    if len(s_str) <= 10:
        s_str = f"{s_str} 00:00:00"
    if len(e_str) <= 10:
        e_str = f"{e_str} 23:00:00"
    s_ts, e_ts = pd.Timestamp(s_str), pd.Timestamp(e_str)
    if not isinstance(s_ts, pd.Timestamp) or not isinstance(e_ts, pd.Timestamp):
        raise ValueError(f"Invalid date bounds: start={start_date!r}, end={end_date!r}")
    if s_ts > e_ts:
        raise ValueError(f"start_date ({s_ts}) must not exceed end_date ({e_ts}).")
    if s_ts < pd.Timestamp(test_start_dt) or e_ts > pd.Timestamp(test_end_dt):
        raise ValueError(f"Date range must lie within [{test_start_dt}, {test_end_dt}].")
    return s_ts, e_ts


def diagnose_date_range(
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    y_true_raw: np.ndarray,
    naive_pred_raw: np.ndarray,
    eval_mask: np.ndarray,
    range_leaderboard: pd.DataFrame,
) -> RangeDiagnosis:
    """Produces an automated plain-language explanation of model behavior on a date range.

    Args:
        start_ts: Normalized start timestamp.
        end_ts: Normalized end timestamp.
        y_true_raw: Ground-truth PM2.5 slice for the date range.
        naive_pred_raw: Naive persistence slice for the date range.
        eval_mask: Boolean genuine-observation mask for the date range.
        range_leaderboard: Leaderboard DataFrame sorted by MAE ascending.

    Returns:
        Populated ``RangeDiagnosis`` summary.
    """
    mask = np.asarray(eval_mask, dtype=bool)
    yt_obs = np.asarray(y_true_raw, dtype=np.float64)[mask]
    yn_obs = np.asarray(naive_pred_raw, dtype=np.float64)[mask]
    jumps = np.abs(yt_obs - yn_obs)

    max_pm = float(yt_obs.max())
    mean_pm = float(yt_obs.mean())
    n_jumps = int((jumps > 30.0).sum())
    mae_winner = str(range_leaderboard.index[0])
    rmse_winner = str(range_leaderboard["RMSE (µg/m3)"].idxmin())

    if max_pm > 450.0:
        explanation = (
            f"Kabut asap ekstrem tinggi (puncak {max_pm:.0f} µg/m3, rata-rata {mean_pm:.1f} µg/m3) — "
            "model tanpa batas atap daun seperti TimesFM v3.0 lebih leluasa mengejar puncak."
        )
    elif n_jumps >= max(5, len(yt_obs) // 15):
        explanation = (
            f"Fluktuasi tajam / sapuan angin cepat ({n_jumps} jam berubah >30 µg/m3, puncak {max_pm:.0f} µg/m3) — "
            "ensemble 200 pohon (RandomForest) / boosting sangat diuntungkan."
        )
    else:
        explanation = (
            f"Pola harian terkendali (rata-rata {mean_pm:.1f} µg/m3, puncak {max_pm:.0f} µg/m3) — "
            "spesialis pola cuaca lokal seperti HistGradientBoosting sangat presisi."
        )

    return RangeDiagnosis(
        start_ts=start_ts,
        end_ts=end_ts,
        observed_hours=int(len(yt_obs)),
        mean_pm25=round(mean_pm, 2),
        max_pm25=round(max_pm, 2),
        rapid_jump_hours=n_jumps,
        mae_winner=mae_winner,
        rmse_winner=rmse_winner,
        explanation=explanation,
    )
