"""Page 1: Beranda — Ringkasan Eksekutif, KPI, Alur Sistem, dan Indeks US EPA."""

import streamlit as st

from beijing_pm25.web.charts import plot_benchmark_metric_bars
from beijing_pm25.web.state import (
    ALL_MODELS,
    get_epa_metrics_df,
    get_leaderboard_df,
    get_loaded_models,
)
from beijing_pm25.web.ui import (
    render_air_quality_guide_image,
    render_hero_banner,
    render_html_block,
    render_section_header,
    render_step_cards,
)


def render_home_page() -> None:
    """Renders the Home / Executive Overview page in Liquid Glass style."""
    leaderboard_df = get_leaderboard_df()
    epa_df = get_epa_metrics_df()

    best_mae_model = str(leaderboard_df["MAE (µg/m3)"].idxmin())
    best_mae_val = float(leaderboard_df.loc[best_mae_model, "MAE (µg/m3)"])
    best_rmse_model = str(leaderboard_df["RMSE (µg/m3)"].idxmin())
    best_rmse_val = float(leaderboard_df.loc[best_rmse_model, "RMSE (µg/m3)"])
    best_r2_val = float(leaderboard_df.loc[best_rmse_model, "R2"])
    best_alarm_model = str(epa_df["Alarm >150 Acc (%)"].idxmax())
    best_alarm_val = float(epa_df.loc[best_alarm_model, "Alarm >150 Acc (%)"])

    render_hero_banner(
        eyebrow="CRISP-DM × MLOPS · PERINGATAN DINI KUALITAS UDARA",
        title="Sistem Prediksi Kualitas Udara Beijing (PM2.5)",
        subtitle_html=(
            "Platform analitik dan inferensi untuk meramalkan konsentrasi <strong>PM2.5 (µg/m³) satu jam ke depan</strong> "
            "secara bebas kebocoran data (<em>Zero Data Leakage</em>), membandingkan <strong>7 arsitektur Machine Learning "
            "dan Foundation Model Deep Learning</strong> dengan pemuatan memori <em>On-Demand Lazy Loading</em>."
        ),
        tags=[
            f"{len(ALL_MODELS)} Model Teruji",
            "43.800 Jam Sensor (2010–2014)",
            f"Alarm >150 Tertinggi: {best_alarm_val:.2f}% ({best_alarm_model})",
            "Standar 6-Kategori US EPA",
        ],
    )

    # Row 1: 4 Primary KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric(
            label="Model Tersedia",
            value=f"{len(ALL_MODELS)} Model",
            delta=f"{len(get_loaded_models())} aktif di RAM",
            delta_color="off",
            help="4 Pipeline Scikit-Learn + 2 Varian Foundation Model PyTorch (TimesFM v3.0 Zero-Shot & + Kovariat) + 1 Causal Persistence Baseline.",
        )
    with c2:
        st.metric(
            label="Juara MAE (Test 2014)",
            value=best_mae_model,
            delta=f"MAE {best_mae_val:.3f} µg/m³ (#1)",
            help=f"{best_mae_model} mencapai rata-rata kesalahan absolut terendah sepanjang 8.661 jam asli tahun 2014.",
        )
    with c3:
        st.metric(
            label="Juara RMSE & R²",
            value=f"{best_rmse_val:.3f} µg/m³",
            delta=f"{best_rmse_model} · R² {best_r2_val:.4f}",
            help=f"Alarm Bahaya >150 µg/m³ tertinggi dicapai oleh {best_alarm_model} ({best_alarm_val:.2f}%).",
        )
    with c4:
        st.metric(
            label="Dataset (2010–2014)",
            value="43.800 Jam",
            delta="Test: 8.661 jam asli",
            delta_color="off",
            help="Train: 2010–2012 | Validation: 2013 | Final Test: 2014.",
        )

    # Row 2: System Workflow & Lazy-Loading Architecture
    render_section_header(
        eyebrow="ARSITEKTUR PIPELINE",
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
        eyebrow="RINGKASAN PERFORMA TEST 2014",
        title="Peringkat Akurasi 7 Model pada Data Uji",
        subtitle="Perbandingan langsung rata-rata kesalahan absolut (MAE) dan sensitivitas kesalahan besar (RMSE) pada 8.661 jam asli.",
    )
    fig_bars = plot_benchmark_metric_bars(leaderboard_df)
    st.plotly_chart(fig_bars, width="stretch", theme=None)

    # Row 4: Air Quality Status Guide — US EPA vs China (Beijing) via IQAir
    render_section_header(
        eyebrow="STANDAR KESELAMATAN PUBLIK",
        title="Panduan Kualitas Udara PM2.5: Standar US EPA vs Tiongkok (Beijing)",
        subtitle=(
            "Perbandingan ambang batas PM2.5 (µg/m³) antara US EPA (diterapkan otomatis pada hasil ramalan sistem), "
            "standar nasional Tiongkok untuk konteks lokal Beijing, serta pedoman WHO 2024."
        ),
    )
    render_air_quality_guide_image()

    # Row 5: Interactive Navigation Guide
    render_section_header(
        eyebrow="EKSPLORASI DASHBOARD",
        title="Panduan Menu Navigasi",
        subtitle="Pilih modul yang ingin Anda telusuri secara langsung dari ringkasan di bawah atau melalui bilah samping.",
    )
    nav_pages = st.session_state.get("_nav_pages", {})
    nav_items = [
        (
            "MODUL 01 · DATA & EDA",
            "Penjelasan Data & Eksplorasi",
            "Telusuri sumber dataset Beijing, kamus satuan 19 fitur cuaca dan fitur lag, protokol pencegahan kebocoran data, serta grafik interaktif tren, distribusi, dan korelasi.",
            "data-eda",
            "Buka Penjelasan Data & EDA",
        ),
        (
            "MODUL 02 · BENCHMARK",
            "Tentang Model & Evaluasi",
            "Bandingkan cara kerja dan keunggulan ketujuh model, inspeksi tabel komparasi metrik dengan sorotan pemenang otomatis, dan analisis kurva Aktual vs Prediksi pada episode 2014.",
            "models-benchmark",
            "Buka Model & Evaluasi",
        ),
        (
            "MODUL 03 · INTERAKTIF",
            "Uji Coba Ramal (Playground)",
            "Pilih skenario historis nyata atau modifikasi parameter cuaca secara bebas (Simulasi What-If), aktifkan 1 hingga 7 model secara lazy-load, dan lihat status peringatan EPA.",
            "forecasting-playground",
            "Buka Uji Coba Ramal",
        ),
    ]

    cols = st.columns(3)
    for col, (kicker, title, desc, page_key, btn_label) in zip(cols, nav_items, strict=False):
        with col:
            render_html_block(
                f"""
                <article class="lg-nav-card">
                    <div class="lg-nav-card-kicker">{kicker}</div>
                    <h3>{title}</h3>
                    <p>{desc}</p>
                </article>
                """
            )
            target_page = nav_pages.get(page_key)
            if target_page is not None:
                st.page_link(
                    target_page,
                    label=btn_label,
                    icon=":material/arrow_forward:",
                    width="stretch",
                )
