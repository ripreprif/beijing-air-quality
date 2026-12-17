"""Interactive Plotly chart builders harmonized with the Liquid Glass design system.

All charts use Plotly (`plotly.graph_objects` / `plotly.subplots`) with translucent
surfaces, crisp typographic hierarchy, unified hover tooltips, and clickable legend toggles.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from beijing_pm25.web.state import (
    BLIND_MODEL_COLORS,
    MODEL_COLORS,
    TIMESFM_COV_MODEL,
    TIMESFM_ZERO_SHOT_MODEL,
)

_TIMESFM_PI_META: dict[str, tuple[str, str, str, str]] = {
    TIMESFM_COV_MODEL: (
        "timesfm_cov_q10",
        "timesfm_cov_q90",
        "rgba(79, 70, 229, 0.14)",
        "Pita P10–P90 TimesFM (+ Kovariat)",
    ),
    TIMESFM_ZERO_SHOT_MODEL: (
        "timesfm_q10",
        "timesfm_q90",
        "rgba(5, 150, 105, 0.15)",
        "Pita P10–P90 TimesFM (Zero-Shot)",
    ),
}

GLASS_GRID_COLOR = "rgba(15, 23, 42, 0.075)"
GLASS_AXIS_LINE = "rgba(15, 23, 42, 0.14)"
GLASS_INK = "#0b1324"
GLASS_MUTED = "#475569"

PLOTLY_LAYOUT_DEFAULTS: dict[str, object] = {
    "template": "plotly_white",
    "paper_bgcolor": "rgba(0, 0, 0, 0)",
    "plot_bgcolor": "rgba(255, 255, 255, 0.34)",
    "font": {
        "family": "SF Pro Display, Segoe UI Variable, Inter, system-ui, -apple-system, sans-serif",
        "size": 12,
        "color": GLASS_INK,
    },
    "title": {
        "font": {"size": 15, "color": GLASS_INK},
        "x": 0.01,
        "xanchor": "left",
    },
    "hovermode": "x unified",
    "hoverlabel": {
        "bgcolor": "rgba(255, 255, 255, 0.95)",
        "bordercolor": "rgba(15, 118, 110, 0.28)",
        "font": {"color": GLASS_INK, "size": 12},
    },
    "margin": {"l": 54, "r": 26, "t": 62, "b": 48},
    "xaxis": {
        "showgrid": True,
        "gridcolor": GLASS_GRID_COLOR,
        "linecolor": GLASS_AXIS_LINE,
        "zeroline": False,
        "tickfont": {"color": GLASS_MUTED},
        "title": {"font": {"color": GLASS_MUTED, "size": 12}},
    },
    "yaxis": {
        "showgrid": True,
        "gridcolor": GLASS_GRID_COLOR,
        "linecolor": GLASS_AXIS_LINE,
        "zerolinecolor": GLASS_AXIS_LINE,
        "tickfont": {"color": GLASS_MUTED},
        "title": {"font": {"color": GLASS_MUTED, "size": 12}},
    },
}


def plot_eda_timeseries(df: pd.DataFrame, resolution: str = "Harian (Rata-rata)") -> go.Figure:
    """Builds an interactive chronological PM2.5 trend chart colored by Train/Val/Test split."""
    fig = go.Figure()

    split_meta = [
        (("train",), "Train (2010–2012)", "#0f766e"),
        (("val", "validation"), "Validation (2013)", "#d97706"),
        (("test",), "Test (2014)", "#2563eb"),
    ]

    if resolution == "Per Jam (Khusus 2014 - Detail)":
        sub = df.loc[df["split"] == "test", ["pm2.5"]].copy()
        fig.add_trace(
            go.Scatter(
                x=sub.index,
                y=sub["pm2.5"],
                mode="lines",
                name="Test 2014 (Per Jam)",
                line={"color": "#2563eb", "width": 1.25},
                hovertemplate="%{y:.1f} µg/m³<extra>Test 2014</extra>",
            )
        )
        title_suffix = "Resolusi Per Jam (Tahun Uji 2014)"
    else:
        rule = "1D" if "Harian" in resolution else "1W"
        for split_keys, label, color in split_meta:
            part = df.loc[df["split"].isin(split_keys), "pm2.5"].resample(rule).mean()
            fig.add_trace(
                go.Scatter(
                    x=part.index,
                    y=part.values,
                    mode="lines",
                    name=label,
                    line={"color": color, "width": 1.65 if rule == "1D" else 2.25},
                    hovertemplate=f"%{{y:.1f}} µg/m³<extra>{label}</extra>",
                )
            )
        title_suffix = "Rata-rata Harian (2010–2014)" if rule == "1D" else "Rata-rata Mingguan (2010–2014)"

    fig.add_hline(
        y=150.0,
        line_dash="dash",
        line_color="#dc2626",
        line_width=1.4,
        annotation_text="Ambang Alarm EPA (150 µg/m³)",
        annotation_position="top right",
        annotation_font_color="#b91c1c",
        annotation_bgcolor="rgba(255, 255, 255, 0.88)",
        annotation_bordercolor="rgba(220, 38, 38, 0.30)",
        annotation_borderpad=3,
    )

    fig.update_layout(PLOTLY_LAYOUT_DEFAULTS)
    fig.update_layout(
        title={"text": f"Tren Kronologis Konsentrasi PM2.5 Beijing — {title_suffix}"},
        xaxis_title="Waktu (Kronologis Bebas Kebocoran Data)",
        yaxis_title="Konsentrasi PM2.5 (µg/m³)",
        height=500,
        margin={"l": 54, "r": 26, "t": 62, "b": 124},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.37,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(255, 255, 255, 0.65)",
        },
        xaxis={
            "title": {"standoff": 14},
            "rangeslider": {
                "visible": True,
                "thickness": 0.06,
                "bgcolor": "rgba(255, 255, 255, 0.45)",
                "bordercolor": GLASS_AXIS_LINE,
            },
        },
    )
    return fig


def plot_target_distribution(df: pd.DataFrame, log_scale: bool = False) -> go.Figure:
    """Builds an interactive histogram of genuine observed PM2.5 readings."""
    obs = df.loc[df["is_observed"].astype(bool), "pm2.5"].dropna()
    values = np.log1p(obs.to_numpy(dtype=float)) if log_scale else obs.to_numpy(dtype=float)

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=values,
            nbinsx=75,
            marker_color="rgba(15, 118, 110, 0.82)",
            marker_line_color="rgba(255, 255, 255, 0.85)",
            marker_line_width=0.6,
            name="Observasi Sensor Asli",
            hovertemplate="Rentang: %{x}<br>Jumlah Jam: %{y:,}<extra></extra>",
        )
    )

    if not log_scale:
        med_val = float(np.median(values))
        mean_val = float(np.mean(values))
        fig.add_vline(
            x=med_val,
            line_dash="dot",
            line_color="#1d4ed8",
            line_width=2,
            annotation_text=f"Median: {med_val:.1f}",
            annotation_position="top",
            annotation_font_color="#1d4ed8",
        )
        fig.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color="#b45309",
            line_width=2,
            annotation_text=f"Mean: {mean_val:.1f}",
            annotation_position="top right",
            annotation_font_color="#92400e",
        )
        fig.add_vline(
            x=150.0,
            line_dash="solid",
            line_color="#dc2626",
            line_width=1.8,
            annotation_text="Alarm EPA: 150",
            annotation_position="top right",
            annotation_font_color="#b91c1c",
        )

    fig.update_layout(PLOTLY_LAYOUT_DEFAULTS)
    fig.update_layout(
        title={
            "text": (
                "Distribusi Logaritmik log(1 + PM2.5)"
                if log_scale
                else "Distribusi Konsentrasi PM2.5 Asli (Skewness Positif)"
            )
        },
        xaxis_title="log(1 + PM2.5)" if log_scale else "Konsentrasi PM2.5 (µg/m³)",
        yaxis_title="Frekuensi (Jumlah Jam)",
        hovermode="closest",
        height=400,
    )
    return fig


def plot_epa_category_donut(df: pd.DataFrame) -> go.Figure:
    """Builds an interactive donut chart of the 6 US EPA PM2.5 categories."""
    obs = df.loc[df["is_observed"].astype(bool), "pm2.5"].dropna().to_numpy(dtype=float)
    bins = [-np.inf, 9.0, 35.4, 55.4, 125.4, 225.4, np.inf]
    labels = [
        "1. Baik (<=9)",
        "2. Sedang (9.1–35.4)",
        "3. Sensitif (35.5–55.4)",
        "4. Tidak Sehat (55.5–125.4)",
        "5. Sangat Tdk Sehat (125.5–225.4)",
        "6. Berbahaya (>225.4)",
    ]
    colors = ["#059669", "#ca8a04", "#ea580c", "#dc2626", "#7c3aed", "#991b1b"]

    cats = pd.cut(obs, bins=bins, labels=labels)
    counts = pd.Series(cats).value_counts().reindex(labels, fill_value=0)

    fig = go.Figure(
        data=[
            go.Pie(
                labels=counts.index.tolist(),
                values=counts.to_numpy(dtype=int).tolist(),
                hole=0.52,
                marker={"colors": colors, "line": {"color": "rgba(255, 255, 255, 0.92)", "width": 2}},
                textinfo="percent",
                hovertemplate="<b>%{label}</b><br>%{value:,} jam (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(PLOTLY_LAYOUT_DEFAULTS)
    fig.update_layout(
        title={"text": "Proporsi Jam Berdasarkan 6 Kategori US EPA"},
        hovermode="closest",
        height=400,
        legend={"orientation": "v", "yanchor": "middle", "y": 0.5, "bgcolor": "rgba(0,0,0,0)"},
    )
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Builds an interactive Spearman correlation matrix strictly on Train observed data."""
    train_obs = df.loc[(df["split"] == "train") & (df["is_observed"].astype(bool))].copy()
    feature_map = {
        "pm2.5": "PM2.5 (Target)",
        "DEWP": "DEWP (Titik Embun)",
        "TEMP": "TEMP (Suhu)",
        "PRES": "PRES (Tekanan)",
        "temp_dewp_spread": "Spread (TEMP-DEWP)",
        "wind_speed": "Kecepatan Angin",
        "Iws_log": "log1p(Akum. Angin)",
        "Ir": "Jam Hujan (Ir)",
        "Is": "Jam Salju (Is)",
        "cbwd_NW": "Angin Barat Laut (NW)",
        "cbwd_SE": "Angin Tenggara (SE)",
        "hour_sin": "Siklus Jam (sin)",
        "month_cos": "Siklus Bulan (cos)",
    }
    cols = [c for c in feature_map if c in train_obs.columns]
    corr = train_obs[cols].corr(method="spearman").round(2)
    pretty_labels = [feature_map[c] for c in cols]

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.to_numpy(),
            x=pretty_labels,
            y=pretty_labels,
            colorscale="RdBu_r",
            zmin=-1.0,
            zmax=1.0,
            text=corr.to_numpy(),
            texttemplate="%{text:.2f}",
            textfont={"size": 10},
            hovertemplate="<b>%{y}</b> vs <b>%{x}</b><br>Korelasi Spearman: <b>%{z:.3f}</b><extra></extra>",
            colorbar={"title": "Spearman r", "outlinewidth": 0},
        )
    )
    fig.update_layout(PLOTLY_LAYOUT_DEFAULTS)
    fig.update_layout(
        title={"text": "Matriks Korelasi Spearman Antar Fitur (Train 2010–2012)"},
        hovermode="closest",
        height=550,
        xaxis={"tickangle": -35, "showgrid": False},
        yaxis={"autorange": "reversed", "showgrid": False},
    )
    return fig


def plot_benchmark_metric_bars(leaderboard_df: pd.DataFrame) -> go.Figure:
    """Builds side-by-side MAE and RMSE horizontal bar charts highlighting the #1 winner."""
    mae_col = "MAE (µg/m3)"
    rmse_col = "RMSE (µg/m3)"

    mae_sorted = leaderboard_df.sort_values(mae_col, ascending=False)
    rmse_sorted = leaderboard_df.sort_values(rmse_col, ascending=False)

    best_mae_model = str(leaderboard_df[mae_col].idxmin())
    best_rmse_model = str(leaderboard_df[rmse_col].idxmin())

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Test MAE 2014 (µg/m³)",
            "Test RMSE 2014 (µg/m³)",
        ),
        horizontal_spacing=0.22,
    )

    mae_colors = ["#0f766e" if m == best_mae_model else "rgba(100, 116, 139, 0.52)" for m in mae_sorted.index]
    mae_texts = [
        f"{v:.3f} (#1)" if m == best_mae_model else f"{v:.3f}"
        for m, v in zip(mae_sorted.index, mae_sorted[mae_col], strict=False)
    ]
    fig.add_trace(
        go.Bar(
            x=mae_sorted[mae_col],
            y=mae_sorted.index.tolist(),
            orientation="h",
            marker={"color": mae_colors, "line": {"color": "rgba(255, 255, 255, 0.85)", "width": 1}},
            text=mae_texts,
            textposition="outside",
            name="MAE",
            hovertemplate="<b>%{y}</b><br>MAE: %{x:.3f} µg/m³<extra></extra>",
        ),
        row=1,
        col=1,
    )

    rmse_colors = ["#1d4ed8" if m == best_rmse_model else "rgba(100, 116, 139, 0.52)" for m in rmse_sorted.index]
    rmse_texts = [
        f"{v:.3f} (#1)" if m == best_rmse_model else f"{v:.3f}"
        for m, v in zip(rmse_sorted.index, rmse_sorted[rmse_col], strict=False)
    ]
    fig.add_trace(
        go.Bar(
            x=rmse_sorted[rmse_col],
            y=rmse_sorted.index.tolist(),
            orientation="h",
            marker={"color": rmse_colors, "line": {"color": "rgba(255, 255, 255, 0.85)", "width": 1}},
            text=rmse_texts,
            textposition="outside",
            name="RMSE",
            hovertemplate="<b>%{y}</b><br>RMSE: %{x:.3f} µg/m³<extra></extra>",
        ),
        row=1,
        col=2,
    )

    max_mae = float(mae_sorted[mae_col].max())
    max_rmse = float(rmse_sorted[rmse_col].max())
    fig.update_xaxes(range=[0, max_mae * 1.32], title_text="MAE (µg/m³)", gridcolor=GLASS_GRID_COLOR, row=1, col=1)
    fig.update_xaxes(range=[0, max_rmse * 1.32], title_text="RMSE (µg/m³)", gridcolor=GLASS_GRID_COLOR, row=1, col=2)
    fig.update_yaxes(showgrid=False)
    fig.update_layout(PLOTLY_LAYOUT_DEFAULTS)
    fig.update_layout(
        showlegend=False,
        hovermode="closest",
        height=360,
        margin={"l": 165, "r": 42, "t": 52, "b": 46},
    )
    return fig


def plot_actual_vs_predicted_curves(
    sub_df: pd.DataFrame,
    selected_models: list[str],
    show_timesfm_pi: bool = True,
    separate_subplots: bool = False,
) -> go.Figure:
    """Builds an interactive Actual vs Predicted curve comparison for checked models."""
    y_actual = sub_df["y_true_ugm3"].where(sub_df["is_observed"].astype(bool), np.nan)

    if separate_subplots and len(selected_models) > 1:
        n_rows = len(selected_models)
        fig = make_subplots(
            rows=n_rows,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=max(0.035, min(0.075, 0.26 / n_rows)),
            subplot_titles=[f"Aktual Sensor vs {m}" for m in selected_models],
        )
        for idx, model_name in enumerate(selected_models, start=1):
            col_name = f"pred_{model_name}"
            if col_name not in sub_df.columns:
                continue
            if show_timesfm_pi and model_name in _TIMESFM_PI_META:
                q10_col, q90_col, fill_rgba, pi_label = _TIMESFM_PI_META[model_name]
                if q10_col in sub_df.columns and q90_col in sub_df.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=sub_df.index,
                            y=sub_df[q90_col],
                            mode="lines",
                            line={"width": 0},
                            showlegend=False,
                            hoverinfo="skip",
                        ),
                        row=idx,
                        col=1,
                    )
                    fig.add_trace(
                        go.Scatter(
                            x=sub_df.index,
                            y=sub_df[q10_col],
                            mode="lines",
                            line={"width": 0},
                            fill="tonexty",
                            fillcolor=fill_rgba,
                            name=pi_label,
                            hovertemplate=f"{pi_label}<extra></extra>",
                        ),
                        row=idx,
                        col=1,
                    )

            fig.add_trace(
                go.Scatter(
                    x=sub_df.index,
                    y=y_actual,
                    mode="lines",
                    name="Aktual Sensor" if idx == 1 else "Aktual Sensor ",
                    showlegend=(idx == 1),
                    line={"color": "#0b1324", "width": 2.0},
                    hovertemplate="%{y:.1f} µg/m³<extra>Aktual Sensor</extra>",
                ),
                row=idx,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=sub_df.index,
                    y=sub_df[col_name],
                    mode="lines",
                    name=model_name,
                    line={"color": MODEL_COLORS.get(model_name, "#2563eb"), "width": 1.85},
                    hovertemplate=f"%{{y:.1f}} µg/m³<extra>{model_name}</extra>",
                ),
                row=idx,
                col=1,
            )
            fig.add_hline(y=150.0, line_dash="dot", line_color="#dc2626", line_width=1.0, row=idx, col=1)
            fig.update_yaxes(title_text="µg/m³", gridcolor=GLASS_GRID_COLOR, row=idx, col=1)
            fig.update_xaxes(gridcolor=GLASS_GRID_COLOR, row=idx, col=1)

        fig.update_layout(PLOTLY_LAYOUT_DEFAULTS)
        fig.update_layout(
            height=245 * n_rows + 85,
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        )
        return fig

    fig = go.Figure()
    if show_timesfm_pi:
        for model_name in selected_models:
            if model_name not in _TIMESFM_PI_META:
                continue
            q10_col, q90_col, fill_rgba, pi_label = _TIMESFM_PI_META[model_name]
            if q10_col in sub_df.columns and q90_col in sub_df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=sub_df.index,
                        y=sub_df[q90_col],
                        mode="lines",
                        line={"width": 0},
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                fig.add_trace(
                    go.Scatter(
                        x=sub_df.index,
                        y=sub_df[q10_col],
                        mode="lines",
                        line={"width": 0},
                        fill="tonexty",
                        fillcolor=fill_rgba,
                        name=pi_label,
                        hovertemplate=f"{pi_label} (P10): %{{y:.1f}} µg/m³<extra></extra>",
                    )
                )

    fig.add_trace(
        go.Scatter(
            x=sub_df.index,
            y=y_actual,
            mode="lines",
            name="Data Aktual Sensor (PM2.5)",
            line={"color": "#0b1324", "width": 2.4},
            hovertemplate="<b>%{y:.1f} µg/m³</b><extra>Aktual Sensor</extra>",
        )
    )

    for model_name in selected_models:
        col_name = f"pred_{model_name}"
        if col_name not in sub_df.columns:
            continue
        dash_style = "dot" if model_name == "Naive Persistence" else "solid"
        fig.add_trace(
            go.Scatter(
                x=sub_df.index,
                y=sub_df[col_name],
                mode="lines",
                name=model_name,
                line={
                    "color": MODEL_COLORS.get(model_name, "#2563eb"),
                    "width": 1.9,
                    "dash": dash_style,
                },
                hovertemplate=f"%{{y:.1f}} µg/m³<extra>{model_name}</extra>",
            )
        )

    fig.add_hline(
        y=150.0,
        line_dash="dash",
        line_color="#dc2626",
        line_width=1.3,
        annotation_text="Ambang Alarm EPA (150 µg/m³)",
        annotation_position="top right",
        annotation_font_color="#b91c1c",
        annotation_bgcolor="rgba(255, 255, 255, 0.88)",
        annotation_bordercolor="rgba(220, 38, 38, 0.30)",
        annotation_borderpad=3,
    )

    fig.update_layout(PLOTLY_LAYOUT_DEFAULTS)
    fig.update_layout(
        title={"text": "Perbandingan Kurva Interaktif: Aktual Sensor vs Prediksi Model"},
        xaxis_title="Waktu (Tahun Uji 2014 — Klik & Drag untuk Zoom, Klik Legenda untuk Toggle Garis)",
        yaxis_title="Konsentrasi PM2.5 (µg/m³)",
        height=530,
        margin={"l": 54, "r": 26, "t": 62, "b": 122},
        xaxis={"title": {"standoff": 14}},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.28,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(255, 255, 255, 0.65)",
        },
    )
    return fig


def plot_playground_forecast(
    history_df: pd.DataFrame,
    target_ts: pd.Timestamp,
    preds_map: dict[str, float],
    actual_val: float | None = None,
    is_actual_observed: bool = True,
    timesfm_pis: dict[str, tuple[float, float]] | None = None,
) -> go.Figure:
    """Builds an interactive 24-hour context + t-hour forecast trajectory chart with EPA zones."""
    fig = go.Figure()

    max_pi_upper = max((hi for _, hi in timesfm_pis.values()), default=0.0) if timesfm_pis else 0.0
    max_y = max(
        float(history_df["pm2.5"].max()),
        max(preds_map.values()) if preds_map else 50.0,
        float(actual_val) if (actual_val is not None and is_actual_observed) else 0.0,
        max_pi_upper,
    )
    y_ceiling = max(175.0, max_y * 1.18)

    epa_bands = [
        (0.0, 35.4, "rgba(16, 185, 129, 0.06)"),
        (35.4, 125.4, "rgba(245, 158, 11, 0.06)"),
        (125.4, 225.4, "rgba(239, 68, 68, 0.06)"),
        (225.4, max(250.0, y_ceiling), "rgba(127, 29, 29, 0.07)"),
    ]
    for y0, y1, fill in epa_bands:
        if y0 < y_ceiling:
            fig.add_hrect(y0=y0, y1=min(y1, y_ceiling), fillcolor=fill, line_width=0, layer="below")

    fig.add_trace(
        go.Scatter(
            x=history_df.index,
            y=history_df["pm2.5"],
            mode="lines+markers",
            name="Histori 24 Jam (t-24 s.d. t-1)",
            line={"color": "#0b1324", "width": 2.4},
            marker={"size": 6, "color": "#0b1324", "line": {"width": 1.2, "color": "#ffffff"}},
            hovertemplate="Histori %{x|%d %b %H:%M}: <b>%{y:.1f} µg/m³</b><extra></extra>",
        )
    )

    last_ts = history_df.index[-1]
    last_pm = float(history_df["pm2.5"].iloc[-1])

    for model_name, pred_val in preds_map.items():
        color = MODEL_COLORS.get(model_name, "#2563eb")
        error_y_cfg = None
        if timesfm_pis and model_name in timesfm_pis:
            q10, q90 = timesfm_pis[model_name]
            error_y_cfg = {
                "type": "data",
                "symmetric": False,
                "array": [max(0.0, q90 - pred_val)],
                "arrayminus": [max(0.0, pred_val - q10)],
                "color": color,
                "thickness": 2.0,
                "width": 6,
            }

        fig.add_trace(
            go.Scatter(
                x=[last_ts, target_ts],
                y=[last_pm, pred_val],
                mode="lines",
                line={"color": color, "width": 2.0, "dash": "dash"},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[target_ts],
                y=[pred_val],
                mode="markers",
                name=f"Ramalan {model_name}: {pred_val:.1f} µg/m³",
                marker={"size": 13, "color": color, "symbol": "diamond", "line": {"width": 1.6, "color": "#ffffff"}},
                error_y=error_y_cfg,
                hovertemplate=f"<b>{model_name}</b><br>Target %{{x|%d %b %Y %H:%M}}: <b>%{{y:.2f}} µg/m³</b><extra></extra>",
            )
        )

    if actual_val is not None and is_actual_observed:
        fig.add_trace(
            go.Scatter(
                x=[target_ts],
                y=[actual_val],
                mode="markers",
                name=f"Aktual Sensor (Referensi): {actual_val:.1f} µg/m³",
                marker={"size": 14, "color": "#0b1324", "symbol": "star", "line": {"width": 1.6, "color": "#fbbf24"}},
                hovertemplate="<b>Aktual Sensor Asli</b><br>%{x|%d %b %Y %H:%M}: <b>%{y:.1f} µg/m³</b><extra></extra>",
            )
        )

    fig.add_hline(
        y=150.0,
        line_dash="dot",
        line_color="#dc2626",
        line_width=1.4,
        annotation_text="Ambang Alarm EPA (>150 µg/m³)",
        annotation_position="top left",
        annotation_font_color="#b91c1c",
        annotation_bgcolor="rgba(255, 255, 255, 0.88)",
        annotation_bordercolor="rgba(220, 38, 38, 0.30)",
        annotation_borderpad=3,
    )

    fig.update_layout(PLOTLY_LAYOUT_DEFAULTS)
    fig.update_layout(
        title={"text": f"Lintasan Histori 24 Jam & Ramalan Target ({target_ts.strftime('%Y-%m-%d %H:%M')})"},
        xaxis_title="Waktu (Jam)",
        yaxis_title="Konsentrasi PM2.5 (µg/m³)",
        yaxis={"range": [0, y_ceiling]},
        hovermode="closest",
        height=505,
        margin={"l": 54, "r": 26, "t": 62, "b": 110},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(255, 255, 255, 0.65)",
        },
    )
    return fig


def plot_blind_day_forecast(
    day_df: pd.DataFrame,
    target_ts: pd.Timestamp,
    selected_models: list[str],
) -> go.Figure:
    """Builds a full-day (00:00–23:00) pure Train-only blind forecast vs actual 2014 comparison chart."""
    fig = go.Figure()
    y_actual = day_df["y_true_ugm3"].where(day_df["is_observed"].astype(bool), np.nan)

    max_vals = [150.0]
    if y_actual.notna().any():
        max_vals.append(float(y_actual.max()))
    for model_name in selected_models:
        col = f"pred_{model_name}"
        if col in day_df.columns:
            max_vals.append(float(day_df[col].max()))
    y_ceiling = max(175.0, max(max_vals) * 1.18)

    epa_bands = [
        (0.0, 35.4, "rgba(16, 185, 129, 0.06)"),
        (35.4, 125.4, "rgba(245, 158, 11, 0.06)"),
        (125.4, 225.4, "rgba(239, 68, 68, 0.06)"),
        (225.4, max(250.0, y_ceiling), "rgba(127, 29, 29, 0.07)"),
    ]
    for y0, y1, fill in epa_bands:
        if y0 < y_ceiling:
            fig.add_hrect(y0=y0, y1=min(y1, y_ceiling), fillcolor=fill, line_width=0, layer="below")

    # Highlight the exact target hour chosen by the user
    fig.add_vrect(
        x0=target_ts - pd.Timedelta(minutes=30),
        x1=target_ts + pd.Timedelta(minutes=30),
        fillcolor="rgba(15, 118, 110, 0.11)",
        line_width=1,
        line_color="rgba(15, 118, 110, 0.35)",
        layer="below",
    )

    # Actual 2014 sensor curve across the full 24 hours
    fig.add_trace(
        go.Scatter(
            x=day_df.index,
            y=y_actual,
            mode="lines+markers",
            name="Fakta Aktual Sensor 2014 (00:00–23:00)",
            line={"color": "#0b1324", "width": 2.4},
            marker={"size": 5.5, "color": "#0b1324"},
            hovertemplate="<b>Aktual 2014</b> %{x|%H:%M}: <b>%{y:.1f} µg/m³</b><extra></extra>",
        )
    )

    # Pure Train-only blind model curves across the full day + target hour diamond
    for model_name in selected_models:
        col = f"pred_{model_name}"
        if col not in day_df.columns:
            continue
        color = BLIND_MODEL_COLORS.get(model_name, "#2563eb")
        dash = "dot" if "Seasonal" in model_name else "solid"
        fig.add_trace(
            go.Scatter(
                x=day_df.index,
                y=day_df[col],
                mode="lines",
                name=model_name,
                line={"color": color, "width": 2.0, "dash": dash},
                hovertemplate=f"<b>{model_name}</b> %{{x|%H:%M}}: <b>%{{y:.1f}} µg/m³</b><extra></extra>",
            )
        )
        target_pred = float(day_df.loc[target_ts, col])
        fig.add_trace(
            go.Scatter(
                x=[target_ts],
                y=[target_pred],
                mode="markers",
                showlegend=False,
                marker={"size": 11, "color": color, "symbol": "diamond", "line": {"width": 1.5, "color": "#ffffff"}},
                hovertemplate=f"<b>{model_name} (Jam Target)</b><br>%{{x|%d %b %H:%M}}: <b>%{{y:.2f}} µg/m³</b><extra></extra>",
            )
        )

    # Gold-rimmed star marker on actual target hour if observed
    if bool(day_df.loc[target_ts, "is_observed"]):
        actual_t = float(day_df.loc[target_ts, "y_true_ugm3"])
        fig.add_trace(
            go.Scatter(
                x=[target_ts],
                y=[actual_t],
                mode="markers",
                name=f"Fakta Target ({target_ts.strftime('%H:%M')}): {actual_t:.1f} µg/m³",
                marker={"size": 14, "color": "#0b1324", "symbol": "star", "line": {"width": 1.6, "color": "#fbbf24"}},
                hovertemplate="<b>Fakta Aktual Jam Target</b><br>%{x|%d %b %Y %H:%M}: <b>%{y:.1f} µg/m³</b><extra></extra>",
            )
        )

    fig.add_hline(
        y=150.0,
        line_dash="dot",
        line_color="#dc2626",
        line_width=1.4,
        annotation_text="Ambang Alarm EPA (>150 µg/m³)",
        annotation_position="top right",
        annotation_font_color="#b91c1c",
        annotation_bgcolor="rgba(255, 255, 255, 0.88)",
        annotation_bordercolor="rgba(220, 38, 38, 0.30)",
        annotation_borderpad=3,
    )

    fig.update_layout(PLOTLY_LAYOUT_DEFAULTS)
    fig.update_layout(
        title={
            "text": (
                f"Tebakan Buta Murni Train (2010–2012) vs Fakta Aktual — "
                f"{target_ts.strftime('%d %b %Y')} (Sorotan: {target_ts.strftime('%H:%M')})"
            )
        },
        xaxis_title="Jam pada Tanggal Terpilih (2014)",
        yaxis_title="Konsentrasi PM2.5 (µg/m³)",
        yaxis={"range": [0, y_ceiling]},
        xaxis={"tickformat": "%H:%M", "title": {"standoff": 14}},
        hovermode="x unified",
        height=520,
        margin={"l": 54, "r": 42, "t": 62, "b": 122},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.26,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(255, 255, 255, 0.65)",
        },
    )
    return fig


def plot_horizon_degradation_curves(
    per_horizon_df: pd.DataFrame,
    selected_models: list[str] | None = None,
) -> go.Figure:
    """Builds side-by-side MAE and RMSE degradation curves from H+1 to H+6 across models."""
    available_models = list(dict.fromkeys(per_horizon_df["Model"].astype(str).tolist()))
    models_to_plot = [m for m in (selected_models or available_models) if m in available_models]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Degradasi Error MAE (H+1 s.d. H+6)",
            "Degradasi Error RMSE (H+1 s.d. H+6)",
        ),
        horizontal_spacing=0.12,
    )

    for model_name in models_to_plot:
        sub = per_horizon_df.loc[per_horizon_df["Model"] == model_name].sort_values("Step")
        color = MODEL_COLORS.get(model_name, "#2563eb")
        dash = "dot" if model_name == "Naive Persistence" else "solid"
        fig.add_trace(
            go.Scatter(
                x=sub["Horizon"],
                y=sub["MAE (µg/m3)"],
                mode="lines+markers",
                name=model_name,
                legendgroup=model_name,
                line={"color": color, "width": 2.3, "dash": dash},
                marker={"size": 7, "color": color, "line": {"width": 1.2, "color": "#ffffff"}},
                hovertemplate=f"<b>{model_name}</b><br>%{{x}} MAE: <b>%{{y:.3f}} µg/m³</b><extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=sub["Horizon"],
                y=sub["RMSE (µg/m3)"],
                mode="lines+markers",
                name=model_name,
                legendgroup=model_name,
                showlegend=False,
                line={"color": color, "width": 2.3, "dash": dash},
                marker={"size": 7, "color": color, "line": {"width": 1.2, "color": "#ffffff"}},
                hovertemplate=f"<b>{model_name}</b><br>%{{x}} RMSE: <b>%{{y:.3f}} µg/m³</b><extra></extra>",
            ),
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text="Jarak Horizon Ramalan", gridcolor=GLASS_GRID_COLOR, row=1, col=1)
    fig.update_xaxes(title_text="Jarak Horizon Ramalan", gridcolor=GLASS_GRID_COLOR, row=1, col=2)
    fig.update_yaxes(title_text="MAE (µg/m³)", gridcolor=GLASS_GRID_COLOR, row=1, col=1)
    fig.update_yaxes(title_text="RMSE (µg/m³)", gridcolor=GLASS_GRID_COLOR, row=1, col=2)
    fig.update_layout(PLOTLY_LAYOUT_DEFAULTS)
    fig.update_layout(
        height=450,
        margin={"l": 54, "r": 26, "t": 56, "b": 106},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(255, 255, 255, 0.65)",
        },
    )
    return fig


def plot_playground_forecast_h6(
    history_df: pd.DataFrame,
    target_ts: pd.Timestamp,
    preds_map_h6: dict[str, list[float]],
    actual_vals_h6: list[float] | None = None,
    observed_flags_h6: list[bool] | None = None,
    timesfm_pis_h6: dict[str, tuple[list[float], list[float]]] | None = None,
) -> go.Figure:
    """Builds a 24h context + 6-hour-ahead (t..t+5) fan/trajectory forecast chart with TimesFM P10-P90 bands."""
    fig = go.Figure()
    horizon = max((len(v) for v in preds_map_h6.values()), default=6)
    future_ts = pd.date_range(target_ts, periods=horizon, freq="h")

    max_vals: list[float] = [float(history_df["pm2.5"].max()), 150.0]
    for seq in preds_map_h6.values():
        if seq:
            max_vals.append(float(max(seq)))
    if actual_vals_h6 is not None and observed_flags_h6 is not None:
        obs_actuals = [v for v, ok in zip(actual_vals_h6, observed_flags_h6, strict=False) if ok]
        if obs_actuals:
            max_vals.append(float(max(obs_actuals)))
    if timesfm_pis_h6:
        for _, q90_seq in timesfm_pis_h6.values():
            if q90_seq:
                max_vals.append(float(max(q90_seq)))
    y_ceiling = max(175.0, max(max_vals) * 1.18)

    epa_bands = [
        (0.0, 35.4, "rgba(16, 185, 129, 0.06)"),
        (35.4, 125.4, "rgba(245, 158, 11, 0.06)"),
        (125.4, 225.4, "rgba(239, 68, 68, 0.06)"),
        (225.4, max(250.0, y_ceiling), "rgba(127, 29, 29, 0.07)"),
    ]
    for y0, y1, fill in epa_bands:
        if y0 < y_ceiling:
            fig.add_hrect(y0=y0, y1=min(y1, y_ceiling), fillcolor=fill, line_width=0, layer="below")

    # Subtle shaded region marking the 6-hour forecast window (t .. t+5)
    fig.add_vrect(
        x0=future_ts[0] - pd.Timedelta(minutes=30),
        x1=future_ts[-1] + pd.Timedelta(minutes=30),
        fillcolor="rgba(15, 118, 110, 0.06)",
        line_width=1,
        line_dash="dot",
        line_color="rgba(15, 118, 110, 0.30)",
        layer="below",
    )

    last_ts = history_df.index[-1]
    last_pm = float(history_df["pm2.5"].iloc[-1])

    # TimesFM P10-P90 uncertainty fan bands across H+1..H+6
    if timesfm_pis_h6:
        for model_name, (q10_seq, q90_seq) in timesfm_pis_h6.items():
            meta = _TIMESFM_PI_META.get(model_name)
            fill_rgba = meta[2] if meta else "rgba(5, 150, 105, 0.15)"
            pi_label = meta[3] if meta else f"Pita P10–P90 {model_name}"
            x_band = [last_ts, *future_ts.tolist()]
            y_hi = [last_pm, *q90_seq]
            y_lo = [last_pm, *q10_seq]
            fig.add_trace(
                go.Scatter(
                    x=x_band,
                    y=y_hi,
                    mode="lines",
                    line={"width": 0},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=x_band,
                    y=y_lo,
                    mode="lines",
                    line={"width": 0},
                    fill="tonexty",
                    fillcolor=fill_rgba,
                    name=pi_label,
                    hovertemplate=f"{pi_label} (P10): %{{y:.1f}} µg/m³<extra></extra>",
                )
            )

    # 24-hour historical sensor curve (t-24 .. t-1)
    fig.add_trace(
        go.Scatter(
            x=history_df.index,
            y=history_df["pm2.5"],
            mode="lines+markers",
            name="Histori 24 Jam (t-24 s.d. t-1)",
            line={"color": "#0b1324", "width": 2.4},
            marker={"size": 5.5, "color": "#0b1324", "line": {"width": 1.1, "color": "#ffffff"}},
            hovertemplate="Histori %{x|%d %b %H:%M}: <b>%{y:.1f} µg/m³</b><extra></extra>",
        )
    )

    # Dashed 6-step forecast trajectories per selected model
    for model_name, pred_seq in preds_map_h6.items():
        color = MODEL_COLORS.get(model_name, "#2563eb")
        x_traj = [last_ts, *future_ts.tolist()]
        y_traj = [last_pm, *pred_seq]
        fig.add_trace(
            go.Scatter(
                x=x_traj,
                y=y_traj,
                mode="lines+markers",
                name=f"Lintasan {model_name}",
                line={"color": color, "width": 2.2, "dash": "dash"},
                marker={
                    "size": [0] + [9] * len(pred_seq),
                    "color": color,
                    "symbol": "diamond",
                    "line": {"width": 1.3, "color": "#ffffff"},
                },
                hovertemplate=f"<b>{model_name}</b><br>%{{x|%d %b %H:%M}}: <b>%{{y:.2f}} µg/m³</b><extra></extra>",
            )
        )

    # Ground-truth observed PM2.5 across t..t+5 (for historical verification mode)
    if actual_vals_h6 is not None and observed_flags_h6 is not None:
        actual_series = [v if ok else np.nan for v, ok in zip(actual_vals_h6, observed_flags_h6, strict=False)]
        if any(observed_flags_h6):
            fig.add_trace(
                go.Scatter(
                    x=[last_ts, *future_ts.tolist()],
                    y=[last_pm, *actual_series],
                    mode="lines+markers",
                    name="Aktual Sensor (t s.d. t+5)",
                    line={"color": "#0b1324", "width": 2.1},
                    marker={
                        "size": [0] + [12] * len(actual_series),
                        "color": "#0b1324",
                        "symbol": "star",
                        "line": {"width": 1.4, "color": "#fbbf24"},
                    },
                    hovertemplate="<b>Aktual Sensor Asli</b><br>%{x|%d %b %H:%M}: <b>%{y:.1f} µg/m³</b><extra></extra>",
                )
            )

    fig.add_hline(
        y=150.0,
        line_dash="dot",
        line_color="#dc2626",
        line_width=1.4,
        annotation_text="Ambang Alarm EPA (>150 µg/m³)",
        annotation_position="top left",
        annotation_font_color="#b91c1c",
        annotation_bgcolor="rgba(255, 255, 255, 0.88)",
        annotation_bordercolor="rgba(220, 38, 38, 0.30)",
        annotation_borderpad=3,
    )

    fig.update_layout(PLOTLY_LAYOUT_DEFAULTS)
    fig.update_layout(
        title={
            "text": (
                f"Lintasan Ramalan 6 Jam ke Depan "
                f"({future_ts[0].strftime('%d %b %Y %H:%M')} s.d. {future_ts[-1].strftime('%H:%M')})"
            )
        },
        xaxis_title="Waktu (24 Jam Histori + 6 Jam Ramalan H+1..H+6)",
        yaxis_title="Konsentrasi PM2.5 (µg/m³)",
        yaxis={"range": [0, y_ceiling]},
        hovermode="x unified",
        height=520,
        margin={"l": 54, "r": 26, "t": 62, "b": 122},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.24,
            "xanchor": "center",
            "x": 0.5,
            "bgcolor": "rgba(255, 255, 255, 0.65)",
        },
    )
    return fig
