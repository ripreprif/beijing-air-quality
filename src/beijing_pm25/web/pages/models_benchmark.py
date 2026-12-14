"""Page 3: Tentang Model & Evaluasi — Profil 7 Model, Tabel Benchmark, Ablasi Kovariat, & Kurva Aktual vs Prediksi."""

from datetime import date
from html import escape

import pandas as pd
import streamlit as st

from beijing_pm25.domain.metrics import compute_forecast_metrics, diagnose_date_range
from beijing_pm25.web.charts import (
    plot_actual_vs_predicted_curves,
    plot_benchmark_metric_bars,
)
from beijing_pm25.web.state import (
    ALL_MODELS,
    MODEL_SPECS,
    TIMESFM_COV_MODEL,
    TIMESFM_ZERO_SHOT_MODEL,
    get_epa_metrics_df,
    get_leaderboard_df,
    get_test_predictions_df,
    get_timesfm_ablation_df,
)
from beijing_pm25.web.ui import (
    render_callout_card,
    render_html_block,
    render_page_header,
    render_section_header,
    render_telemetry_bar,
)

EPISODE_PRESETS: dict[str, tuple[date, date, str]] = {
    "Episode 1 · Badai Kabut Asap Musim Dingin (20–27 Feb 2014)": (
        date(2014, 2, 20),
        date(2014, 2, 27),
        "Menguji daya tahan model saat polusi menumpuk ekstrem hingga >490 µg/m³ selama berhari-hari sebelum tersapu angin.",
    ),
    "Episode 2 · Sapu Bersih Angin Barat Laut (07–12 Okt 2014)": (
        date(2014, 10, 7),
        date(2014, 10, 12),
        "Menguji kecepatan adaptasi model saat PM2.5 terjun bebas dari ~400 µg/m³ ke <15 µg/m³ akibat datangnya angin kencang NW.",
    ),
    "Episode 3 · Transisi Presisi Tinggi Musim Gugur (18–23 Nov 2014)": (
        date(2014, 11, 18),
        date(2014, 11, 23),
        "Menguji ketajaman prediksi pada siklus naik-turun polusi harian dari udara bersih ke level Berbahaya.",
    ),
    "Episode 4 · Udara Bersih Musim Panas (01–07 Agu 2014)": (
        date(2014, 8, 1),
        date(2014, 8, 7),
        "Menguji stabilitas model pada rezim konsentrasi rendah–sedang di musim panas.",
    ),
    "Rentang Tanggal Bebas (Tahun Uji 2014)": (
        date(2014, 1, 1),
        date(2014, 1, 14),
        "Pilih tanggal awal dan akhir secara bebas sepanjang tahun 2014.",
    ),
}


def _build_combined_benchmark_table(leaderboard_df: pd.DataFrame, epa_df: pd.DataFrame) -> pd.DataFrame:
    """Combines error, skill, EPA accuracy, and runtime metrics for all 7 models."""
    merged = leaderboard_df.join(epa_df[["6-Class EPA Acc (%)", "Alarm >150 Acc (%)"]], how="left")
    ordered = [m for m in ALL_MODELS if m in merged.index]
    table = merged.loc[
        ordered,
        [
            "MAE (µg/m3)",
            "RMSE (µg/m3)",
            "MedAE (µg/m3)",
            "R2",
            "Skill_vs_Naive (%)",
            "6-Class EPA Acc (%)",
            "Alarm >150 Acc (%)",
            "Infer Test (s)",
        ],
    ].copy()
    table.columns = [
        "MAE (µg/m³)",
        "RMSE (µg/m³)",
        "MedAE (µg/m³)",
        "R²",
        "Skill vs Naive (%)",
        "6-Kelas EPA (%)",
        "Alarm >150 (%)",
        "Inferensi (s)",
    ]
    return table


def render_models_benchmark_page() -> None:
    """Renders the 7-Model Architecture Reference, Highlighted Leaderboard, Ablation, and Curve Explorer."""
    leaderboard_df = get_leaderboard_df()
    epa_df = get_epa_metrics_df()
    test_preds_df = get_test_predictions_df()
    ablation_df = get_timesfm_ablation_df()

    render_page_header(
        eyebrow="MODUL 02 · MODELING & EVALUATION",
        title="Tentang Model & Evaluasi Performa (Benchmark)",
        subtitle_html=(
            "Evaluasi dilakukan secara adil dan bebas kebocoran data pada <strong>8.661 jam observasi sensor asli</strong> "
            "(<code>is_observed == True</code>) sepanjang tahun uji penuh 2014."
        ),
        meta_chips=[
            f"{len(ALL_MODELS)} Arsitektur Teruji",
            "Test Set Penuh 2014",
            "Metrik Error + Akurasi EPA",
        ],
    )

    # Section 1: Concise Explanation of All 7 Models via st.tabs
    render_section_header(
        eyebrow="PROFIL ARSITEKTUR",
        title=f"Cara Kerja, Keunggulan, & Trade-off Ke-{len(ALL_MODELS)} Model",
        subtitle="Pilih tab model di bawah untuk meninjau metrik utama, mekanisme prediksi, keunggulan, dan keterbatasannya.",
    )
    model_tabs = st.tabs(ALL_MODELS)
    for tab, model_name in zip(model_tabs, ALL_MODELS, strict=False):
        spec = MODEL_SPECS[model_name]
        row = leaderboard_df.loc[model_name]
        epa_row = epa_df.loc[model_name]
        with tab:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Test MAE (2014)", f"{float(row['MAE (µg/m3)']):.3f} µg/m³")
            m2.metric("Test RMSE (2014)", f"{float(row['RMSE (µg/m3)']):.3f} µg/m³")
            m3.metric("Skor R²", f"{float(row['R2']):.4f}")
            m4.metric("Waktu Inferensi Test", f"{float(row['Infer Test (s)']):.3f} dtk")

            alarm_acc = float(epa_row["Alarm >150 Acc (%)"])
            render_html_block(
                f"""
                <section class="lg-spec-card">
                    <div class="lg-spec-meta">
                        <span class="lg-glass-chip">{escape(spec["family"])}</span>
                        <span class="lg-glass-chip">{escape(spec["complexity"])}</span>
                        <span class="lg-glass-chip">Akurasi Alarm &gt;150 µg/m³: {alarm_acc:.2f}%</span>
                    </div>
                    <div class="lg-spec-grid">
                        <div class="lg-spec-pane">
                            <div class="lg-spec-label">Cara Kerja</div>
                            <p class="lg-spec-body">{escape(spec["how_it_works"])}</p>
                        </div>
                        <div class="lg-spec-pane is-pro">
                            <div class="lg-spec-label">Keunggulan Utama</div>
                            <p class="lg-spec-body">{escape(spec["pros"])}</p>
                        </div>
                        <div class="lg-spec-pane is-con">
                            <div class="lg-spec-label">Keterbatasan &amp; Trade-off</div>
                            <p class="lg-spec-body">{escape(spec["cons"])}</p>
                        </div>
                    </div>
                </section>
                """
            )

    st.write("")
    with st.expander("Mengapa Pemenang Model Berbeda Antara MAE/RMSE, 6-Kelas EPA, dan Alarm >150 µg/m³?"):
        st.markdown(
            "- **Juara #1 Overall MAE, RMSE, & R² (`TimesFM v3.0 (+ Kovariat)` — MAE `11.186 µg/m³`, RMSE `20.693 µg/m³`, `R² = 0.9510`):** "
            "Memadukan memori konteks 512 jam dengan 12 kovariat cuaca (*past-only*) dan 4 kovariat kalender (*past+future*) "
            "sehingga unggul menyeluruh atas model lokal maupun Zero-Shot univariat (`Skill +6.47%`).\n"
            "- **Juara #1 Akurasi 6-Kelas EPA & Kecepatan Produksi (`HistGradientBoosting` — EPA `80.73%`, MedAE `6.169 µg/m³`, `0.086 dtk`):** "
            "Dilatih mengoptimalkan kerugian absolut (`L1 loss`) dengan 456 fitur lag, sangat cepat dan hemat memori (`~1.2 MB`).\n"
            "- **Juara #1 Alarm Bahaya >150 µg/m³ (`TimesFM v3.0 (Zero-Shot)` — `96.44%`, F1 `91.14%`):** "
            "Meski hanya membaca deret univariat PM2.5 tanpa fitur cuaca, Foundation Model 512 jam ini tetap sangat tajam pada puncak ekstrem `>250 µg/m³`.\n"
            "- **RMSE Terbaik di Kategori ML Lokal (`RandomForest` — `20.797 µg/m³`, `R² = 0.9506`):** "
            "Rata-rata 200 pohon paralel meredam kesalahan besar saat angin Barat Laut tiba-tiba menyapu polusi (`|Δ| > 30 µg/m³`)."
        )

    if ablation_df is not None and not ablation_df.empty:
        with st.expander("Studi Ablasi Kovariat TimesFM v3.0 (Validation 2013 — Alasan Pemilihan cov16_ctx512)"):
            st.markdown(
                "Sebelum dievaluasi pada **Test 2014**, empat kombinasi panjang konteks (`160` vs `512` jam) dan jumlah "
                "kovariat (`10` vs `16` fitur) diuji pada **Validation 2013** agar pemilihan konfigurasi bebas kebocoran data. "
                "Konfigurasi **`cov16_ctx512`** (12 kovariat cuaca *past-only* + 4 kalender *past+future*, konteks 512 jam) "
                "mencapai **Val MAE (`12.389 µg/m³`)** dan **Val RMSE (`23.314 µg/m³`)** terendah dengan cakupan pita `P10–P90` "
                "terkalibrasi baik (`PICP 79.48%` mendekati target nominal `80%`)."
            )
            ab_display = ablation_df.rename(
                columns={
                    "Config": "Konfigurasi",
                    "Context_Len": "Konteks (Jam)",
                    "PastOnly_Covs": "Kov. Cuaca (Past-Only)",
                    "PastFuture_Covs": "Kov. Kalender (Past+Future)",
                    "MAE (µg/m3)": "Val MAE (µg/m³)",
                    "RMSE (µg/m3)": "Val RMSE (µg/m³)",
                    "MedAE (µg/m3)": "Val MedAE (µg/m³)",
                    "R2": "Val R²",
                    "Alert_Acc_>150 (%)": "Alarm >150 (%)",
                    "Alert_F1_>150 (%)": "Alarm F1 (%)",
                    "Skill_vs_Naive (%)": "Skill vs Naive (%)",
                    "PICP_P10_P90 (%)": "PICP P10–P90 (%)",
                    "Infer_Val_T4 (s)": "Infer Val (s)",
                }
            )
            ab_lower = [
                c for c in ["Val MAE (µg/m³)", "Val RMSE (µg/m³)", "Val MedAE (µg/m³)"] if c in ab_display.columns
            ]
            ab_higher = [
                c for c in ["Val R²", "Alarm >150 (%)", "Alarm F1 (%)", "Skill vs Naive (%)"] if c in ab_display.columns
            ]
            ab_styled = (
                ab_display.style.highlight_min(
                    subset=ab_lower,
                    props="background-color: rgba(16, 185, 129, 0.16); color: #065f46; font-weight: 700;",
                )
                .highlight_max(
                    subset=ab_higher,
                    props="background-color: rgba(16, 185, 129, 0.16); color: #065f46; font-weight: 700;",
                )
                .format(
                    {
                        "Val MAE (µg/m³)": "{:.3f}",
                        "Val RMSE (µg/m³)": "{:.3f}",
                        "Val MedAE (µg/m³)": "{:.3f}",
                        "Val R²": "{:.4f}",
                        "Alarm >150 (%)": "{:.2f}%",
                        "Alarm F1 (%)": "{:.2f}%",
                        "Skill vs Naive (%)": "{:+.2f}%",
                        "PICP P10–P90 (%)": "{:.2f}%",
                        "Infer Val (s)": "{:.1f}",
                    }
                )
            )
            st.dataframe(ab_styled, width="stretch", hide_index=True)

    # Section 2: Highlighted Performance Comparison Table & Bar Chart
    render_section_header(
        eyebrow="PAPAN PERINGKAT TEST 2014",
        title="Tabel Komparasi Performa Seluruh Model",
        subtitle="Sel bernuansa hijau menandakan skor terbaik pada setiap metrik (error & inferensi: makin kecil makin baik; R², Skill, & Akurasi: makin besar makin baik).",
    )
    bench_table = _build_combined_benchmark_table(leaderboard_df, epa_df)

    lower_is_better = [
        "MAE (µg/m³)",
        "RMSE (µg/m³)",
        "MedAE (µg/m³)",
        "Inferensi (s)",
    ]
    higher_is_better = [
        "R²",
        "Skill vs Naive (%)",
        "6-Kelas EPA (%)",
        "Alarm >150 (%)",
    ]

    styled_table = (
        bench_table.style.highlight_min(
            subset=lower_is_better,
            props="background-color: rgba(16, 185, 129, 0.16); color: #065f46; font-weight: 700;",
        )
        .highlight_max(
            subset=higher_is_better,
            props="background-color: rgba(16, 185, 129, 0.16); color: #065f46; font-weight: 700;",
        )
        .format(
            {
                "MAE (µg/m³)": "{:.3f}",
                "RMSE (µg/m³)": "{:.3f}",
                "MedAE (µg/m³)": "{:.3f}",
                "R²": "{:.4f}",
                "Skill vs Naive (%)": "{:+.2f}%",
                "6-Kelas EPA (%)": "{:.2f}%",
                "Alarm >150 (%)": "{:.2f}%",
                "Inferensi (s)": "{:.3f}",
            }
        )
    )
    st.dataframe(styled_table, width="stretch")
    st.plotly_chart(plot_benchmark_metric_bars(leaderboard_df), width="stretch", theme=None)

    # Section 3: Interactive Actual vs Predicted Curve Explorer
    render_section_header(
        eyebrow="INSPEKSI KURVA PER JAM",
        title="Grafik Interaktif: Data Aktual Sensor vs Prediksi Model",
        subtitle="Uji respons tiap model pada episode badai kabut asap, sapuan angin Barat Laut, maupun rentang kustom 2014.",
    )
    ctrl_col1, ctrl_col2 = st.columns([1.15, 1.35])
    with ctrl_col1:
        preset_key = st.selectbox(
            "Episode Uji atau Rentang Kustom (2014)",
            options=list(EPISODE_PRESETS.keys()),
            index=0,
        )
        default_start, default_end, preset_desc = EPISODE_PRESETS[preset_key]

        date_selection = st.date_input(
            "Rentang Tanggal Tahun 2014",
            value=(default_start, default_end),
            min_value=date(2014, 1, 1),
            max_value=date(2014, 12, 31),
        )
        if isinstance(date_selection, tuple) and len(date_selection) == 2:
            start_d, end_d = date_selection
        elif isinstance(date_selection, date):
            start_d, end_d = date_selection, date_selection
        else:
            start_d, end_d = default_start, default_end

    with ctrl_col2:
        selected_models = st.multiselect(
            "Model yang Dibandingkan",
            options=ALL_MODELS,
            default=[TIMESFM_COV_MODEL, "HistGradientBoosting", TIMESFM_ZERO_SHOT_MODEL, "Naive Persistence"],
        )
        opt_c1, opt_c2 = st.columns(2)
        with opt_c1:
            show_pi = st.toggle("Tampilkan Pita P10–P90 TimesFM", value=True)
        with opt_c2:
            separate_view = st.toggle("Pisahkan Subplot per Model", value=False)

    render_telemetry_bar(
        [
            ("Rentang Aktif", f"{start_d.strftime('%d %b %Y')} – {end_d.strftime('%d %b %Y')}"),
            ("Konteks Episode", preset_desc),
        ]
    )

    if not selected_models:
        st.warning("Pilih minimal 1 model di atas untuk menampilkan grafik perbandingan kurva.")
        return

    start_str = start_d.strftime("%Y-%m-%d 00:00:00")
    end_str = end_d.strftime("%Y-%m-%d 23:59:59")
    sub_df = test_preds_df.loc[start_str:end_str].copy()

    if sub_df.empty:
        st.error("Rentang tanggal yang dipilih tidak memiliki baris data di tahun 2014.")
        return

    fig_curves = plot_actual_vs_predicted_curves(
        sub_df=sub_df,
        selected_models=selected_models,
        show_timesfm_pi=show_pi,
        separate_subplots=separate_view,
    )
    st.plotly_chart(fig_curves, width="stretch", theme=None)

    # Local Window Diagnosis & Mini Leaderboard (strictly on genuine sensor hours)
    obs_mask = sub_df["is_observed"].astype(bool).to_numpy()
    if int(obs_mask.sum()) == 0:
        st.warning("Rentang ini tidak memiliki jam observasi sensor asli untuk dievaluasi.")
        return

    y_true = sub_df["y_true_ugm3"].to_numpy()
    y_naive = sub_df["pred_Naive Persistence"].to_numpy()
    local_rows = []
    for model_name in selected_models:
        m = compute_forecast_metrics(y_true, sub_df[f"pred_{model_name}"].to_numpy(), obs_mask)
        local_rows.append({"Model": model_name, "MAE (µg/m3)": m["MAE (µg/m3)"], "RMSE (µg/m3)": m["RMSE (µg/m3)"]})
    local_lb = pd.DataFrame(local_rows).set_index("Model").sort_values("MAE (µg/m3)")

    start_ts, end_ts = sub_df.index[0], sub_df.index[-1]
    diag = diagnose_date_range(start_ts, end_ts, y_true, y_naive, obs_mask, local_lb)
    winner_mae = float(local_lb["MAE (µg/m3)"].iloc[0])

    st.write("")
    d1, d2, d3 = st.columns([1.05, 1.0, 1.55])
    d1.metric("Juara MAE Rentang Ini", diag.mae_winner, f"MAE Lokal: {winner_mae:.2f} µg/m³")
    d2.metric(
        "Rata-rata & Puncak Aktual",
        f"{diag.mean_pm25:.1f} µg/m³",
        f"Puncak: {diag.max_pm25:.0f} µg/m³ ({diag.observed_hours} jam)",
        delta_color="off",
    )
    with d3:
        render_callout_card(
            label="Diagnosis Rezim Otomatis",
            body_html=f"{escape(diag.explanation)} <strong>(Juara RMSE: {escape(diag.rmse_winner)})</strong>",
        )

    render_section_header(
        title="Peringkat Lokal Model Terpilih",
        subtitle="Skor MAE dan RMSE dihitung hanya pada jam observasi sensor asli dalam rentang tanggal aktif.",
    )
    st.dataframe(
        local_lb.style.highlight_min(
            props="background-color: rgba(16, 185, 129, 0.16); color: #065f46; font-weight: 700;"
        ).format("{:.3f}"),
        width="stretch",
    )
