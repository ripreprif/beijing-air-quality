"""Page 1: Beranda — Ringkasan Eksekutif, KPI, Alur Sistem, dan Indeks US EPA."""

import streamlit as st

from beijing_pm25.web.charts import plot_benchmark_metric_bars, plot_horizon_degradation_curves
from beijing_pm25.web.state import (
    HORIZON_MODE_H1,
    HORIZON_MODE_H6,
    HORIZON_MODES,
    get_epa_metrics_df,
    get_h6_epa_metrics_df,
    get_h6_leaderboard_df,
    get_h6_per_horizon_df,
    get_leaderboard_df,
    has_h6_reports,
)
from beijing_pm25.web.ui import (
    render_air_quality_guide_image,
    render_page_header,
    render_section_header,
    render_step_cards,
)


def render_home_page() -> None:
    """Renders the Home / Executive Overview page in Liquid Glass style."""
    render_page_header(
        title="Prakiraan PM2.5 Per Jam di Beijing",
        subtitle="Prediksi PM2.5 (µg/m³) horizon 1 jam (t) & 6 jam (t s.d. t+5) · data 2010–2014, uji 2014.",
    )

    h6_ready = has_h6_reports()
    if h6_ready:
        horizon_mode = st.segmented_control(
            "Mode Horizon Ramalan",
            options=HORIZON_MODES,
            default=HORIZON_MODE_H1,
            required=True,
            key="home_horizon_mode",
        )
    else:
        horizon_mode = HORIZON_MODE_H1

    is_h6 = horizon_mode == HORIZON_MODE_H6 and h6_ready
    if is_h6:
        leaderboard_df = get_h6_leaderboard_df()
        epa_df = get_h6_epa_metrics_df()
        per_h_df = get_h6_per_horizon_df()
        scope_label = "Agregat 6 Jam (H+1..H+6) · Test 2014"
        obs_metric_val = "8 755"
        obs_metric_delta = "jendela × 6 jam (2014)"
    else:
        leaderboard_df = get_leaderboard_df()
        epa_df = get_epa_metrics_df()
        per_h_df = None
        scope_label = "Test 2014"
        obs_metric_val = "8 661"
        obs_metric_delta = "dari 8 760 jam (2014)"

    best_mae_model = str(leaderboard_df["MAE (µg/m3)"].idxmin())
    best_mae_val = float(leaderboard_df.loc[best_mae_model, "MAE (µg/m3)"])
    best_rmse_model = str(leaderboard_df["RMSE (µg/m3)"].idxmin())
    best_rmse_val = float(leaderboard_df.loc[best_rmse_model, "RMSE (µg/m3)"])
    best_r2_val = float(leaderboard_df.loc[best_rmse_model, "R2"])
    best_alarm_model = str(epa_df["Alarm >150 Acc (%)"].idxmax())
    best_alarm_val = float(epa_df.loc[best_alarm_model, "Alarm >150 Acc (%)"])

    # Row 1: 4 Primary KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            label=f"MAE terbaik · {scope_label}",
            value=f"{best_mae_val:.3f} µg/m³",
            delta=best_mae_model,
            delta_color="off",
            help=f"{best_mae_model} mencapai rata-rata kesalahan absolut terendah pada evaluasi {scope_label}.",
        )
    with c2:
        st.metric(
            label=f"RMSE terbaik · {scope_label}",
            value=f"{best_rmse_val:.3f} µg/m³",
            delta=f"{best_rmse_model} · R² {best_r2_val:.4f}",
            delta_color="off",
            help=f"{best_rmse_model} mencapai RMSE terendah dan R² tertinggi pada data uji 2014.",
        )
    with c3:
        st.metric(
            label="Akurasi alarm >150 µg/m³",
            value=f"{best_alarm_val:.2f}%",
            delta=best_alarm_model,
            delta_color="off",
            help=f"Akurasi deteksi alarm bahaya >150 µg/m³ tertinggi dicapai oleh {best_alarm_model}.",
        )
    with c4:
        st.metric(
            label="Cakupan uji teramati",
            value=obs_metric_val,
            delta=obs_metric_delta,
            delta_color="off",
            help="Train: 2010–2012 | Validation: 2013 | Final Test: 2014 (evaluasi hanya pada is_observed == True).",
        )

    # Row 2: System Workflow & Lazy-Loading Architecture
    render_section_header(
        title="Alur Kerja Sistem (End-to-End CRISP-DM × MLOps)",
        subtitle="Empat tahap terisolasi dari pembersihan sensor kronologis hingga klasifikasi status kesehatan US EPA.",
    )
    render_step_cards(
        [
            (
                "01",
                "Akuisisi & Anti-Leakage",
                "Data sensor per jam (2010–2014) dibagi secara <strong>kronologis murni</strong> sebelum transformasi. "
                "Celah sensor pada Validation dan Test hanya memakai <em>causal forward-fill</em> serta dievaluasi ketat pada "
                "<code>is_observed == True</code>.",
            ),
            (
                "02",
                "Rekayasa Fitur Fisika",
                "Mengekstrak <strong>19 fitur per jam</strong> (kecepatan angin sesaat, selisih suhu–titik embun, "
                "encoding waktu siklikal sin/cos, arah angin) yang disusun ke jendela geser 24 jam menjadi "
                "<strong>456 fitur lag kausal</strong>.",
            ),
            (
                "03",
                "Komparasi 7 Arsitektur",
                "Membandingkan <strong>Naive Persistence</strong>, <strong>Ridge</strong>, <strong>DecisionTree</strong>, "
                "<strong>RandomForest</strong>, <strong>HistGradientBoosting</strong>, serta 2 varian Foundation Model "
                "330M parameter <strong>TimesFM v3.0 (Zero-Shot &amp; + Kovariat)</strong> dari Google Research.",
            ),
            (
                "04",
                "Lazy-Load & Status EPA",
                "Setiap model dimuat ke RAM <strong>hanya saat dipanggil</strong> (<code>@st.cache_resource</code>) agar "
                "efisien memori, lalu dipetakan otomatis ke <strong>6 tingkat kualitas udara US EPA</strong> beserta saran mitigasi.",
            ),
        ],
        columns=4,
    )

    # Row 3: Quick Visual Snapshot of the 7 Models
    render_section_header(
        title=(
            "Peringkat Akurasi 7 Model (Agregat 6 Jam: H+1 s.d. H+6)"
            if is_h6
            else "Peringkat Akurasi 7 Model pada Data Uji"
        ),
        subtitle=(
            "Perbandingan MAE dan RMSE agregat 6 jam ke depan beserta kurva degradasi akurasi dari H+1 sampai H+6."
            if is_h6
            else "Perbandingan langsung rata-rata kesalahan absolut (MAE) dan sensitivitas kesalahan besar (RMSE) pada 8.661 jam asli."
        ),
    )
    fig_bars = plot_benchmark_metric_bars(leaderboard_df)
    st.plotly_chart(fig_bars, width="stretch", theme=None)

    if is_h6 and per_h_df is not None:
        st.plotly_chart(plot_horizon_degradation_curves(per_h_df), width="stretch", theme=None)

    # Row 4: Air Quality Status Guide — US EPA vs China (Beijing) via IQAir
    render_section_header(
        title="Panduan Kualitas Udara PM2.5: Standar US EPA vs Tiongkok (Beijing)",
        subtitle=(
            "Perbandingan ambang batas PM2.5 (µg/m³) antara US EPA (diterapkan otomatis pada hasil ramalan sistem), "
            "standar nasional Tiongkok untuk konteks lokal Beijing, serta pedoman WHO 2024."
        ),
    )
    render_air_quality_guide_image()

    # Row 5: Single Glossary Reference Link
    glossary_page = st.session_state.get("_nav_pages", {}).get("glosarium")
    if glossary_page is not None:
        st.caption("Butuh penjelasan istilah teknis, fitur cuaca, model, atau metrik evaluasi?")
        st.page_link(
            glossary_page,
            label="Buka Glosarium",
            icon=":material/menu_book:",
        )
