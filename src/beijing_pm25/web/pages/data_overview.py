"""Page 2: Penjelasan Data & EDA — Sumber, Kamus Fitur, Protokol Anti-Leakage, & Grafik Plotly."""

import pandas as pd
import streamlit as st

from beijing_pm25.web.charts import (
    plot_correlation_heatmap,
    plot_eda_timeseries,
    plot_epa_category_donut,
    plot_target_distribution,
)
from beijing_pm25.web.state import get_cleaned_dataset_df
from beijing_pm25.web.ui import (
    render_callout_card,
    render_html_block,
    render_page_header,
    render_section_header,
    render_step_cards,
)


def _get_feature_dictionary_df() -> pd.DataFrame:
    """Returns the complete feature dictionary table with category, units, and physical meaning."""
    rows = [
        (
            "Target & Autoregresif",
            "pm2.5 (Lag t-24..t-1)",
            "µg/m³",
            "Konsentrasi partikel halus PM2.5 pada 24 jam sebelumnya (target prediksi pada jam ke-t).",
        ),
        (
            "Cuaca Asli",
            "DEWP",
            "°C",
            "Titik embun (Dew Point) — indikator kelembapan absolut udara yang memicu penggumpalan aerosol.",
        ),
        ("Cuaca Asli", "TEMP", "°C", "Suhu udara permukaan per jam."),
        (
            "Cuaca Asli",
            "PRES",
            "hPa",
            "Tekanan atmosfer permukaan (tekanan tinggi musim dingin sering menahan polutan di dekat tanah).",
        ),
        ("Cuaca Asli", "Ir", "Jam", "Akumulasi jam hujan beruntun (efek pencucian basah / wet scavenging polutan)."),
        ("Cuaca Asli", "Is", "Jam", "Akumulasi jam salju beruntun."),
        (
            "Rekayasa Fisika",
            "wind_speed",
            "m/s",
            "Kecepatan angin sesaat hasil de-akumulasi selisih Iws saat arah angin bertahan.",
        ),
        (
            "Rekayasa Fisika",
            "Iws_log",
            "log(1 + m/s)",
            "Transformasi logaritmik kecepatan angin kumulatif untuk meredam kemencengan ekstrem.",
        ),
        (
            "Rekayasa Fisika",
            "temp_dewp_spread",
            "°C",
            "Selisih (TEMP - DEWP): semakin mendekati 0 °C berarti udara makin jenuh/lembap dan berisiko kabut asap.",
        ),
        (
            "Arah Angin (One-Hot)",
            "cbwd_NW",
            "Biner (0/1)",
            "Angin Barat Laut (Northwest) — angin pegunungan kering dan kencang penyapu bersih polusi Beijing.",
        ),
        (
            "Arah Angin (One-Hot)",
            "cbwd_SE",
            "Biner (0/1)",
            "Angin Tenggara (Southeast) — membawa massa udara lembap dan emisi industri regional ke Beijing.",
        ),
        ("Arah Angin (One-Hot)", "cbwd_NE", "Biner (0/1)", "Angin Timur Laut (Northeast)."),
        (
            "Arah Angin (One-Hot)",
            "cbwd_cv",
            "Biner (0/1)",
            "Angin Tenang & Variabel (Calm/Variable) — memicu stagnasi udara dan penumpukan PM2.5 dengan cepat.",
        ),
        (
            "Waktu Siklikal",
            "hour_sin, hour_cos",
            "[-1, 1]",
            "Representasi trigonometri siklus 24 jam harian (jam 23:00 tersambung mulus dengan jam 00:00).",
        ),
        (
            "Waktu Siklikal",
            "dow_sin, dow_cos",
            "[-1, 1]",
            "Representasi trigonometri siklus 7 hari mingguan (aktivitas lalu lintas hari kerja vs akhir pekan).",
        ),
        (
            "Waktu Siklikal",
            "month_sin, month_cos",
            "[-1, 1]",
            "Representasi trigonometri siklus 12 bulan musiman (pemanas batu bara musim dingin vs musim panas).",
        ),
    ]
    return pd.DataFrame(rows, columns=["Kelompok Fitur", "Nama Fitur", "Satuan", "Deskripsi & Makna Fisika Atmosfer"])


def _get_feature_changes_df() -> pd.DataFrame:
    """Returns a concise summary table of removed vs engineered features from Stage 3 Data Preparation."""
    rows = [
        ("Dihapus", "No", "Nomor urut baris (1–43.824) tanpa makna fisis yang berisiko memicu korelasi palsu."),
        (
            "Dihapus",
            "year, month, day, hour (mentah)",
            "Digabung menjadi indeks datetime kronologis dan digantikan oleh encoding siklikal sin/cos.",
        ),
        (
            "Dihapus",
            "Iws (mentah)",
            "Digantikan oleh wind_speed sesaat dan Iws_log agar bebas lonjakan ekor panjang.",
        ),
        (
            "Ditambahkan",
            "wind_speed, Iws_log, temp_dewp_spread",
            "3 fitur fisika meteorologi penangkap ventilasi angin dan kejenuhan uap air.",
        ),
        (
            "Ditambahkan",
            "6 Fitur Siklikal (sin/cos) + 4 One-Hot cbwd",
            "Menyatukan kontinuitas waktu melingkar dan arah mata angin menjadi total 19 fitur per jam.",
        ),
        (
            "Sliding Window",
            "456 Fitur Lag Tabular (24 Jam × 19 Fitur)",
            "Matriks input model ML tabular (t-24 s.d. t-1) tanpa menyentuh fitur jam ke-t (Serving Boundary).",
        ),
    ]
    return pd.DataFrame(rows, columns=["Status", "Komponen Fitur", "Alasan Rekayasa Data"])


def _fmt_id_int(value: int) -> str:
    """Formats an integer with Indonesian dot thousands separators."""
    return f"{value:,}".replace(",", ".")


def render_data_overview_page() -> None:
    """Renders the Data Overview, Preprocessing & Interactive EDA page."""
    df = get_cleaned_dataset_df()

    total_rows = len(df)
    obs_rows = int(df["is_observed"].astype(bool).sum())
    missing_filled = total_rows - obs_rows
    missing_pct = (missing_filled / total_rows) * 100.0 if total_rows else 0.0

    render_page_header(
        eyebrow="MODUL 01 · DATA UNDERSTANDING & PREPARATION",
        title="Penjelasan Data & Eksplorasi Interaktif (EDA)",
        subtitle_html=(
            "Sumber dataset: <strong>UCI Machine Learning Repository — Beijing PM2.5 Hourly Dataset</strong> "
            "(Stasiun Pemantau Kualitas Udara Kedutaan Besar AS di Beijing, Tiongkok)."
        ),
        meta_chips=[
            "Resolusi Per Jam (1H)",
            "2 Jan 2010 – 31 Des 2014",
            "19 Fitur Dasar · 456 Lag",
        ],
    )

    # Top Dataset Summary Metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Baris Bersih", f"{_fmt_id_int(total_rows)} Jam", "2 Jan 2010 – 31 Des 2014", delta_color="off")
    c2.metric(
        "Observasi Sensor Asli",
        f"{_fmt_id_int(obs_rows)} Jam",
        f"{obs_rows / total_rows * 100:.2f}% pembacaan valid",
        delta_color="off",
    )
    c3.metric(
        "Celah Diimputasi",
        f"{_fmt_id_int(missing_filled)} Jam",
        f"{missing_pct:.2f}% disaring evaluasi",
        delta_color="off",
    )
    c4.metric("Dimensi Fitur Lag", "456 Kolom", "19 fitur × 24 jam histori", delta_color="off")

    # Section 1: Chronological Split & Zero Data Leakage Architecture
    render_section_header(
        eyebrow="PROTOKOL INTEGRITAS DATA",
        title="Preprocessing & Pencegahan Kebocoran Data (Zero Data Leakage)",
        subtitle="Seluruh pemisahan waktu, imputasi, dan penskalaan dirancang ketat agar informasi masa depan tidak pernah bocor.",
    )

    render_html_block(
        """
        <div class="lg-split-bar-card">
            <div style="font-size:0.82rem; font-weight:700; color:var(--lg-ink);">
                Proporsi Pembagian Kronologis Dataset (43.800 Jam)
            </div>
            <div class="lg-split-track" aria-hidden="true">
                <div class="lg-split-seg" style="flex: 60; background: #0f766e;"></div>
                <div class="lg-split-seg" style="flex: 20; background: #d97706;"></div>
                <div class="lg-split-seg" style="flex: 20; background: #2563eb;"></div>
            </div>
            <div class="lg-split-legend">
                <span class="lg-split-legend-item">
                    <span class="lg-swatch" style="background:#0f766e;" aria-hidden="true"></span>
                    <strong>Train (2010–2012):</strong> 26.280 jam (60%)
                </span>
                <span class="lg-split-legend-item">
                    <span class="lg-swatch" style="background:#d97706;" aria-hidden="true"></span>
                    <strong>Validation (2013):</strong> 8.760 jam (20%)
                </span>
                <span class="lg-split-legend-item">
                    <span class="lg-swatch" style="background:#2563eb;" aria-hidden="true"></span>
                    <strong>Final Test (2014):</strong> 8.760 jam (20%)
                </span>
            </div>
        </div>
        """
    )

    render_step_cards(
        [
            (
                "01",
                "Pembagian Kronologis Ketat",
                "Data tidak pernah diacak (<em>no random shuffle</em>) agar masa depan tidak bocor ke masa lalu. "
                "Evaluasi akhir sepenuhnya terisolasi pada tahun <strong>2014</strong>.",
            ),
            (
                "02",
                "Imputasi Kausal Tanpa Bocor",
                "24 jam pertama (<code>1 Jan 2010</code>) yang kosong dipangkas bersih. Pada <strong>Train</strong>, celah "
                "pendek <=6 jam memakai interpolasi linier; pada <strong>Val & Test</strong> dilarang interpolasi (murni "
                "<em>causal forward-fill</em>) dan metrik hanya dihitung saat <code>is_observed == True</code>.",
            ),
            (
                "03",
                "Fit Scaler & Serving Boundary",
                "<code>MinMaxScaler</code> dan <code>OneHotEncoder</code> di-<em>fit</em> 100% hanya pada <strong>Train</strong>. "
                "Untuk meramal jam <code>t</code>, model hanya menerima fitur cuaca dan PM2.5 hingga jam <code>t-1</code> "
                "(24 jam untuk ML tabular; 512 jam untuk TimesFM v3.0, plus 12 kovariat cuaca <em>past-only</em> dan "
                "4 kovariat kalender <em>past+future</em> pada varian <code>+ Kovariat</code>).",
            ),
        ],
        columns=3,
    )

    # Section 2: Feature Dictionary Tables
    render_section_header(
        eyebrow="DOKUMENTASI FITUR",
        title="Kamus Fitur Input & Rekayasa Fitur",
        subtitle="Rincian satuan, makna meteorologi, dan transformasi fitur dari data mentah hingga matriks lag.",
    )
    tab_dict, tab_changes, tab_sample = st.tabs(
        [
            "Kamus 19 Fitur Dasar & Satuan",
            "Ringkasan Fitur Dihapus vs Ditambahkan",
            "Cuplikan Data Bersih (20 Baris Terakhir)",
        ]
    )
    with tab_dict:
        st.dataframe(_get_feature_dictionary_df(), width="stretch", hide_index=True)
    with tab_changes:
        st.dataframe(_get_feature_changes_df(), width="stretch", hide_index=True)
    with tab_sample:
        st.dataframe(df.tail(20), width="stretch")

    # Section 3: Interactive Plotly EDA Charts
    render_section_header(
        eyebrow="EKSPLORASI VISUAL",
        title="Visualisasi Eksplorasi Data Interaktif (Plotly)",
        subtitle="Gunakan zoom, pan, dan toggle legenda pada grafik untuk menelusuri dinamika musiman dan korelasi cuaca.",
    )
    eda_tab1, eda_tab2, eda_tab3 = st.tabs(
        [
            "Tren Time-Series (2010–2014)",
            "Distribusi Target & Kategori EPA",
            "Korelasi Antar Fitur (Spearman)",
        ]
    )

    with eda_tab1:
        res_choice = st.radio(
            "Resolusi Agregasi Grafik",
            options=["Harian (Rata-rata)", "Mingguan (Rata-rata)", "Per Jam (Khusus 2014 - Detail)"],
            index=0,
            horizontal=True,
        )
        fig_ts = plot_eda_timeseries(df, resolution=res_choice)
        st.plotly_chart(fig_ts, width="stretch", theme=None)
        render_callout_card(
            label="Panduan Interaksi Grafik",
            body_html=(
                "Gunakan <em>range slider</em> di bagian bawah grafik atau seret kursor pada area plot untuk "
                "memperbesar periode badai polusi musim dingin tertentu."
            ),
        )

    with eda_tab2:
        log_toggle = st.toggle("Gunakan Transformasi Logaritmik log(1 + PM2.5)", value=False)
        col_dist, col_donut = st.columns([1.25, 1.0])
        with col_dist:
            st.plotly_chart(plot_target_distribution(df, log_scale=log_toggle), width="stretch", theme=None)
        with col_donut:
            st.plotly_chart(plot_epa_category_donut(df), width="stretch", theme=None)

    with eda_tab3:
        st.plotly_chart(plot_correlation_heatmap(df), width="stretch", theme=None)
        render_callout_card(
            label="Temuan Meteorologi Utama",
            body_html=(
                "Angin Barat Laut (<code>cbwd_NW</code>), kecepatan angin sesaat (<code>wind_speed</code>), dan selisih "
                "suhu–embun (<code>temp_dewp_spread</code>) berkorelasi negatif dengan PM2.5 (efek pembersihan polusi), "
                "sedangkan titik embun (<code>DEWP</code>) dan angin Tenggara (<code>cbwd_SE</code>) berkorelasi positif "
                "(memperkuat akumulasi aerosol)."
            ),
        )
