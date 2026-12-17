# Daftar Tugas Proyek CRISP-DM × MLOps: Peramalan PM2.5 Beijing (`TASKS.md`)

Dokumen ini menyusun dan merekam pelaksanaan rencana kerja lengkap berdasarkan metodologi **CRISP-DM**, standar rekayasa notebook **`mlops-prototyping`**, dan cetak biru pemaketan **`mlops-industrialization`** untuk meramalkan konsentrasi **PM2.5 1 jam ke depan ($t$)** pada data **Test (2014)** menggunakan **Naive/Dummy Baseline**, **4 Pipeline `scikit-learn` (`Ridge`, `DecisionTree`, `RandomForest`, `HistGradientBoosting`)**, dan **Foundation Model `TimesFM v3.0` dari Google Research**.

---

## Pemetaan Tata Letak Baku `mlops-prototyping` di `beijingpm25new.ipynb`

| Bagian Notebook (`mlops-prototyping`) | Padanan Tahap CRISP-DM | Tag Sel & Standar Teknis | Status |
| :--- | :--- | :--- | :---: |
| **1. Title & Purpose** | 1. Business Understanding | Tujuan bisnis peringatan dini, tujuan regresi, & batasan data | ✅ Selesai |
| **2. Imports** | — (Standar Rekayasa) | Pengelompokan *stdlib*, *third-party*, `sklearn` Pipeline, MLflow, & `TimesFM v3.0` | ✅ Selesai |
| **3. Configs** | — (Standar Rekayasa) | Tag `parameters`; `RANDOM_STATE = 42`, `pathlib.Path`, hiperparameter hasil seleksi Val | ✅ Selesai |
| **4. Datasets** | 3. Data Preparation | Tag `export`; fungsi modular, *split-first*, `ColumnTransformer`, `Pipeline(memory=...)`, *Serving Feature Boundary*, & Adaptor `TimesFM v3.0` | ✅ Selesai |
| **5. Analysis (EDA)** | 2. Data Understanding | Ringkasan audit data, korelasi Spearman khusus *Train*, & visualisasi target | ✅ Selesai |
| **6. Modeling** | 4. Modeling | Pelatihan 5 `Pipeline`, seleksi Validation (2013), logging `sqlite:///mlflow.db`, & *Zero-Shot* `TimesFM v3.0` (`ctx=512`) | ✅ Selesai |
| **7. Evaluations** | 5. Evaluation & 6. Deployment | Leaderboard Test (2014), 6 Kategori EPA, diagnostik cuaca, grafik kuantil P10–P90, uji Wilcoxon, & artefak `.joblib`/`.parquet` | ✅ Selesai |

---

## Kronologi Detail Tahapan Kerja

### Tahap A: Fondasi Notebook Berstandar `mlops-prototyping` *(Selesai)*

- [x] **A.1 Struktur 7 Bagian Linier**: Merapikan `beijingpm25new.ipynb` menjadi alur `Title & Purpose -> Imports -> Configs -> Datasets -> Analysis (EDA) -> Modeling -> Evaluations`.
- [x] **A.2 Hoisted Configuration (`Configs`)**: Memusatkan seluruh konstanta, path, batas split waktu, dan hiperparameter pada sel bertag `parameters`.
- [x] **A.3 Pembersihan Data, Rekayasa Fitur, & Split Sebelum Transformasi (`Datasets`)**:
  - Menghapus 24 jam pertama (`2010-01-01`), memperbaiki `DEWP > TEMP` (`1` baris), mengubah `pm2.5 == 0` (`2` baris) menjadi `NaN`, dan menyimpan masker observasi asli `is_observed`.
  - Membagi data secara kronologis tanpa *shuffle* menjadi **Train (`2010–2012`: `26.280` jam)**, **Validation (`2013`: `8.760` jam)**, dan **Test (`2014`: `8.760` jam)**.
- [x] **A.4 `ColumnTransformer`, `Pipeline` Caching, & *Serving Feature Boundary***:
  - `ColumnTransformer` (`15` fitur numerik + `4` kategori One-Hot `cbwd` = `19` fitur/jam) di-`fit` **hanya pada Train**.
  - Matriks fitur DataFrame 2D bernama eksplisit (`X_train_df` `(23967, 456)`, `X_val_df` `(8760, 456)`, `X_test_df` `(8760, 456)`) mematuhi *Serving Feature Boundary*.
- [x] **A.5 Verifikasi *Top-to-Bottom* & Tolok Ukur Awal**:
  - Mencatat acuan awal **Naive Persistence Baseline ($y_{t-1}$)** pada observasi sensor asli (`Test MAE = 11,959 µg/m3`, `Test RMSE = 22,136 µg/m3`).

---

### Tahap B: Penyiapan Lingkungan (`uv` + MLflow SQLite + `TimesFM v3.0`) *(Selesai)*

- [x] **B.1 Penyiapan Lingkungan & Paket Pendukung**:
  - Menginisialisasi proyek MLOps berbasis `uv` (`.venv` CPython `3.14.5`, `pyproject.toml`, `uv.lock`, `.gitignore`, `mise.toml`, `.vscode/settings.json`, `README.md`, `AGENTS.md`).
  - Mengaktifkan `mlflow` (`3.18.1`) pada `sqlite:///mlflow.db` (`ENABLE_MLFLOW = True`).
  - Menginstal `torch` (`2.15.0+cpu`) serta `timesfm` (`3.0.2` dari `google-research/timesfm`) yang terkunci di `uv.lock`.
- [x] **B.2 Verifikasi Checkpoint & Protokol Peramalan Adil `TimesFM v3.0`**:
  - Mengunduh bobot `google/timesfm-3.0-pytorch` (`1,32 GB`, 330M parameter) dan mengintegrasikan fungsi `prepare_timesfm_rolling_queries()` serta *caching* Parquet `run_or_load_timesfm_forecasts()` di Bagian `4.4` notebook.

---

### Tahap C: Modeling — Pelatihan, Tuning, & Pelacakan Eksperimen (Bagian 6 Notebook) *(Selesai)*

- [x] **C.1 Baseline Models (`Naive Persistence` & `DummyMean` Pipeline)**:
  - Melatih `DummyMean` (`Test MAE = 68,809 µg/m3`) dan menetapkan `Naive Persistence` (`Test MAE = 11,959 µg/m3`) sebagai batas bawah pembelajaran model.
- [x] **C.2 Eksperimen `Ridge Regression` Pipeline**:
  - Menguji `alpha` $\in [0.01 .. 100]$ dan target langsung vs `log1p` di Validation (2013); memilih `alpha = 0.1` pada target langsung (`Val MAE = 13,333`, `Val RMSE = 23,600 µg/m3`).
- [x] **C.3 Eksperimen `DecisionTreeRegressor` Pipeline**:
  - Menguji kedalaman `6..12` dan `min_samples_leaf` `15..100` di Validation (2013); memilih `max_depth = 6, min_samples_leaf = 50` (`Val MAE = 13,886 µg/m3`) untuk menekan *overfitting*.
- [x] **C.4 Eksperimen `RandomForestRegressor` Pipeline**:
  - Men-*tuning* `n_estimators = 200, max_depth = 20, min_samples_leaf = 5, max_features = 0.5` (`Val MAE = 12,935 µg/m3` — mengalahkan *Naive Baseline*).
- [x] **C.5 Eksperimen `HistGradientBoostingRegressor` Pipeline**:
  - Membandingkan `squared_error` vs `absolute_error` di Validation (2013); memilih `loss = "absolute_error", learning_rate = 0.05, max_leaf_nodes = 31, l2_regularization = 5.0` (`Val MAE = 12,777 µg/m3` — terbaik di antara seluruh model `scikit-learn`).
- [x] **C.6 Eksperimen *Zero-Shot* `TimesFM v3.0` (`google/timesfm-3.0-pytorch`)**:
  - Menguji panjang konteks (`160` vs `512` jam) serta mode *univariate* vs *covariates* di Validation (2013); memilih konteks panjang **`512` jam** yang meraih **`Val MAE = 12,615 µg/m3`**, lalu mengeksekusi inferensi penuh pada Validation & Test beserta ekstraksi 9 kuantil (`P10`–`P90`) ke `artifacts/*.parquet`.
- [x] **C.7 Inferensi Final & Logging MLflow SQLite**:
  - Mencatat seluruh 7 *runs* beserta hiperparameter, durasi komputasi, dan metrik Val/Test ke `sqlite:///mlflow.db`.

---

### Tahap D: Evaluations & Visualization (Bagian 7 Notebook) *(Selesai)*

- [x] **D.1 Papan Peringkat Komprehensif (*Final Leaderboard Test 2014 — `8.661` Jam Asli*)**:
  - **#1 `HistGradientBoosting`**: `MAE = 11,315 µg/m3` (`Skill +5,39%`), `RMSE = 20,938 µg/m3`, `MedAE = 6,169`, `R2 = 0,9499`, `sMAPE = 16,34%`.
  - **#2 `TimesFM v3.0 (Zero-Shot)`**: `MAE = 11,356 µg/m3` (`Skill +5,04%`), `RMSE = 20,981 µg/m3`, `R2 = 0,9497`, `Cakupan Kuantil P10–P90 = 79,33%` (sangat terkalibrasi terhadap target ideal `80%`!).
  - **#3 `RandomForest`**: `MAE = 11,533 µg/m3` (`Skill +3,56%`), **`RMSE Terbaik = 20,797 µg/m3`**, **`R2 Terbaik = 0,9506`**.
  - **#4 `Naive Persistence`**: `MAE = 11,959 µg/m3`, `RMSE = 22,136 µg/m3`.
  - **#5 `Ridge`**: `MAE = 12,141 µg/m3`, tetapi **`RMSE = 21,356 µg/m3`** (mengalahkan *Naive* pada RMSE saat terjadi lonjakan tajam).
  - **#6 `DecisionTree`**: `MAE = 12,477 µg/m3`, `RMSE = 22,375 µg/m3`.
- [x] **D.2 Evaluasi Peringatan Dini Kualitas Udara (6 Kategori EPA & Alarm Bahaya `> 150 µg/m3`)**:
  - **`HistGradientBoosting`** meraih **Akurasi 6-Kelas EPA tertinggi (`80,73%`)**.
  - **`TimesFM v3.0 (Zero-Shot)`** meraih **Akurasi & F1 Alarm Bahaya `> 150 µg/m3` tertinggi** (`Acc = 96,44%`, `Recall = 91,25%`, `F1 = 91,14%`).
- [x] **D.3 Analisis Diagnostik Kondisional & Visualisasi Standar `mlops-prototyping`**:
  - Membedah MAE per arah angin (`NE`, `NW`, `SE`, `cv`), polusi berbahaya `> 300 µg/m3`, dan perubahan cuaca/sapu bersih angin mendadak `|Δ| > 30 µg/m3` (di mana `RandomForest`, `Ridge`, `HistGradientBoosting`, dan `TimesFM v3.0` menekan error `6–7 µg/m3` lebih rendah daripada *Naive Baseline*).
  - Menyimpan 4 grafik resolusi tinggi yang memisahkan visualisasi keakuratan dan visualisasi ramalan ke `artifacts/` (`fig1_leaderboard_mae_rmse.png`, `fig2_winter_haze_episode_2014.png`, `fig3_feature_importance_and_cm.png`, `fig4_best_forecast_closeness_2014.png`) beserta alat uji mandiri rentang tanggal `uji_rentang_hari_test()`.
- [x] **D.4 Uji Statistik & Penyimpanan Artefak Produksi**:
  - Uji *Wilcoxon Signed-Rank* mengonfirmasi peningkatan `HistGradientBoosting` atas *Naive Baseline* sangat signifikan (`p = 1,07e-28`) dan selisih tipisnya atas `TimesFM v3.0` juga signifikan secara statistik (`p = 3,25e-03`).
  - Menyimpan bundel model operasional `artifacts/best_sklearn_early_warning_bundle.joblib`, tabel prediksi `artifacts/test_2014_all_predictions.parquet`, dan fungsi siap pakai `predict_beijing_pm25_early_warning()`.

---

### Tahap E: Industrialisasi Paket Python (`mlops-industrialization` — Cetak Biru Mesin Inti di `src/`, Tanpa Web UI) *(Selesai)*

> **Tujuan Tahap E**: Mempromosikan logika eksperimen yang sudah matang dan bertag `export` dari `beijingpm25new.ipynb` menjadi paket Python standar produksi di dalam `src/beijing_pm25/` dengan pemisahan tiga lapisan (`domain/`, `io/`, `application/`), konfigurasi tervalidasi (`OmegaConf` + `Pydantic`), dan CLI resmi (`uv run beijing-pm25`), **tanpa mengubah isi `beijingpm25new.ipynb` dan belum membangun antarmuka Web (Streamlit)**.

- [x] **E.1 Persiapan Dependensi & Struktur `src/` Layout**:
  - Menambahkan `omegaconf`, `joblib`, dan `pyarrow` ke `[project.dependencies]` pada `pyproject.toml` lalu menyinkronkan `uv.lock` via `uv sync --all-groups --extra timesfm` *(belum memasang `streamlit` atau pustaka tampilan web)*.
  - Menyiapkan pohon direktori paket `src/beijing_pm25/` yang terdiri atas `domain/`, `io/`, `application/`, `config.py`, dan `scripts.py`, serta direktori konfigurasi `configs/config.yaml`.
  - Memastikan `src/beijing_pm25/__init__.py` bersih dari efek samping saat di-*import* (*no side effects on import*: diverifikasi dengan `test_smoke.py`).

- [x] **E.2 Manajemen Konfigurasi Terpisah & Tervalidasi (`OmegaConf` + `Pydantic`)**:
  - Membuat file `configs/config.yaml` agar tidak ada *path*, batas tanggal, atau hiperparameter yang di-*hardcode* di dalam kode paket (*Config != Code*).
  - Membuat skema validasi ketat menggunakan `pydantic.BaseModel` (`ConfigDict(extra="forbid", frozen=True)`) di `src/beijing_pm25/config.py` (`PathsConfig`, `SplitConfig`, `EpaConfig`, `FeaturesConfig`, `ModelsConfig`, `MLflowConfig`, dan `AppConfig`).
  - Mengimplementasikan `load_config()` dengan `OmegaConf` yang membaca `configs/config.yaml`, menggabungkan *override* argumen CLI (`--set`), lalu memvalidasinya lewat `AppConfig.model_validate(...)` (diuji penuh di `tests/test_config.py`).

- [x] **E.3 Pembangunan Lapisan `Domain` (*Pure Business Logic* — Bebas I/O)**:
  - Menulis kode murni deterministik dengan *Google-style docstrings* dan *type hints* modern (`list[str]`, `X | Y`) tanpa operasi baca/tulis file sedikit pun:
    - `src/beijing_pm25/domain/features.py`: Pembersihan anomali sensor, rekayasa 9 fitur deterministik, pembagian kronologis, imputasi kausal, `ColumnTransformer` (`19` fitur/jam), pembentukan *sliding window* `456` kolom lag (`SupervisedWindowPackage`) sesuai *Serving Feature Boundary*, serta pembentuk *rolling queries* `512` jam `TimesFM v3.0` (`TimesFMRollingQueries`).
    - `src/beijing_pm25/domain/models.py`: Konstruktor `sklearn.pipeline.Pipeline` untuk kelima model terawasi serta pemetaan 6 Kategori Kualitas Udara EPA dan alarm peringatan dini (`> 150 µg/m³`).
    - `src/beijing_pm25/domain/metrics.py`: Perhitungan metrik evaluasi pada observasi sensor asli serta fungsi diagnosis otomatis karakter polusi (`RangeDiagnosis`).

- [x] **E.4 Pembangunan Lapisan `I/O` (*External Side-Effects* — Berbasis Kelas OOP)**:
  - Mengisolasi seluruh interaksi file disk dan database MLflow ke dalam kelas-kelas layanan terkelola:
    - `src/beijing_pm25/io/repositories.py`: Kelas `DatasetRepository` dan `ArtifactRepository` (CSV, Parquet, dan Joblib).
    - `src/beijing_pm25/io/tracking.py`: Kelas `MLflowTrackingService` berbasis SQLite (`sqlite:///mlflow.db`) dengan metode siklus hidup eksplisit `start()`, `log_model_run(...)`, dan `stop()`.

- [x] **E.5 Pembangunan Lapisan `Application` (*Orchestration* — Penghubung `Domain` + `I/O`)**:
  - Merakit alur kerja tingkat tinggi yang siap dicolok ke antarmuka apa pun (CLI, Web, API):
    - `src/beijing_pm25/application/training_pipeline.py`: Kelas `TrainingOrchestrator`.
    - `src/beijing_pm25/application/inference_service.py`: Kelas `EarlyWarningInferenceService` (`load_leaderboard()`, `inspect_test_date_range()`, `predict_from_24h_features()`, dan `predict_at_test_timestamp()`).

- [x] **E.6 Pembuatan Application Entrypoint (`[project.scripts]` CLI)**:
  - Mengimplementasikan `src/beijing_pm25/scripts.py` dan mendaftarkan `beijing-pm25 = "beijing_pm25.scripts:main"` di `pyproject.toml`, mendukung sub-perintah `train`, `leaderboard`, `inspect --start ... --end ...`, dan `predict --timestamp ...` beserta `--set key=value`.

- [x] **E.7 Pengujian Unit (`pytest`), Pembaruan Kontrak Dokumen, & Gerbang Kualitas (`Quality Gate`)**:
  - Menambahkan **15 pengujian otomatis (`15 passed`)** di `tests/` (`test_smoke.py`, `test_config.py`, `test_domain_features.py`, `test_domain_metrics.py`, `test_io_and_services.py`, `test_cli.py`).
  - Memperbarui `AGENTS.md` dan `README.md` untuk mendokumentasikan batas tanggung jawab lapisan `domain/io/application` serta daftar perintah CLI `beijing-pm25`.
  - Meluluskan seluruh gerbang kualitas (`uv run ruff format --check src tests`, `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest`, dan `uv build`) dengan `beijingpm25new.ipynb` tetap utuh 100%.

---

### Tahap F: Antarmuka Deployment Web Streamlit (`src/beijing_pm25/web/` + `streamlit_app.py`) *(Selesai)*

- [x] **F.1 Dependensi & Tema**: Grup opsional `web = ["plotly", "streamlit"]` di `pyproject.toml` (`streamlit 1.68.0`, `plotly 7.2.0`) serta tema terang `.streamlit/config.toml`.
- [x] **F.2 Artefak Per-Model untuk Lazy Loading**: `TrainingOrchestrator` kini mengekspor `artifacts/models/preprocessor.joblib`, `HistGradientBoosting.joblib`, `RandomForest.joblib`, `Ridge.joblib`, dan `DecisionTree.joblib` secara terpisah.
- [x] **F.3 Manajemen State Hemat Memori (`web/state.py`)**: `@st.cache_resource` per model (hanya dimuat saat dipilih), `@st.cache_data` untuk dataset/leaderboard, dan perlindungan RAM `TimesFM v3.0` (cache Parquet 0 MB; bobot PyTorch 1,32 GB hanya dimuat bila pengguna mencentangnya pada simulasi *What-If*).
- [x] **F.4 Grafik Plotly Interaktif (`web/charts.py`)**: Tren time-series, distribusi target, donat 6 kategori EPA, heatmap Spearman (khusus Train), bar MAE/RMSE dengan *highlight* terbaik, kurva Aktual vs Prediksi multi-model (+pita P10–P90), dan lintasan ramalan Playground.
- [x] **F.5 Empat Halaman `st.navigation`**: `1. Beranda` (KPI & alur kerja), `2. Penjelasan Data & EDA`, `3. Tentang Model & Evaluasi` (tabel *highlight* otomatis + kurva per episode + diagnosis rezim), `4. Uji Coba Ramal` (skenario historis, simulasi *What-If*, `st.form` dengan tombol **Jalankan Prediksi**, badge EPA + saran kesehatan).
- [x] **F.6 Pengujian & Quality Gate**: `tests/test_web_app.py` (uji headless `streamlit.testing.v1.AppTest`, termasuk klik tombol prediksi dan verifikasi *lazy loading*). Jalankan: `uv run streamlit run streamlit_app.py`.

# TASKS.md — Streamlit Forecast UI: Hierarchy, Cards & Text Refinement

## Context & Scope
- **Current State:** Core layout, model pipeline, and forecast charts are already decent and functional.
- **Target Problem:** Over-styled/redundant cards, generic "AI SaaS" hero sections, weak typographic hierarchy, and verbose or repetitive text explanations.
- **Stack:** Python, Streamlit, Plotly/Altair/Matplotlib.
- **Strict Negative Constraints:**
  - **Preserve existing structure & ML logic:** Do NOT redesign the overall layout, touch model inference/preprocessing code, or change chart data logic.
  - **Kill card bloat:** Do NOT wrap ordinary paragraphs, explanations, or single sentences inside bordered cards, glassmorphism boxes, `st.info()`, or `st.success()`. Reserve containers/cards strictly for high-signal KPI metrics or distinct interactive panels.
  - **Kill AI hero slop:** Do NOT use marketing fluff (*"Welcome to..."*, *"Powered by cutting-edge AI..."*, *"Unlock actionable insights..."*), gradient hero banners, or decorative pill badges (`NEW`, `AI-POWERED`, `LIVE`).
  - **Minimal emojis:** Strip decorative emojis from headers, cards, and metric labels (0 emojis preferred; max 1 only if functionally marking a status/alert).

---

## Phase 1: Targeted Audit (Run with Opus 5.5 — Medium Effort)
*Do NOT edit any code files in this phase. Inspect the codebase and output a concise checklist of exact changes.*

- [ ] **1.1 Hero & Top-of-Page Audit**
  - Inspect the top header/hero area in `app.py` (or main page).
  - Flag oversized titles, bloated subtitle paragraphs, decorative badges, or unnecessary hero wrapper cards.
  - Propose a compact, functional header: **1 clear title** (what is being forecasted + target variable) + **1 concise subtitle** (under 15 words stating dataset/horizon scope).
- [ ] **1.2 Card & Container Declutter Audit**
  - Audit every custom HTML/CSS card (`st.markdown(..., unsafe_allow_html=True)`), `st.container(border=True)`, and `st.info()`/`st.warning()` block.
  - Classify each card as **Keep** (essential KPI metric or primary control group) or **Flatten** (plain prose, methodology notes, or chart captions trapped inside boxes).
  - Flag nested cards (cards inside cards) and inconsistent padding/border-radius across remaining KPI cards.
- [ ] **1.3 Typographic Hierarchy & Readability Audit**
  - Check heading progression (`st.title` -> `st.header` -> `st.subheader` -> `st.caption`): flag skipped levels or oversized headings used for minor chart labels.
  - Check prose line length and density: flag explanatory text blocks stretching full-width (`>75` characters per line) or exceeding 4 consecutive lines without visual breaks.
  - Check numeric alignment: verify KPI numbers and error metrics (RMSE, MAE, MAPE, R²) use `tabular-nums` / clean visual contrast between the primary number and its label/delta.
- [ ] **1.4 Text Explanation & Copy Precision Audit**
  - Flag generic AI phrasing, repetitive transition words (*"Moreover," "Furthermore," "Notably"*), and filler intros/outros in model explanations and chart interpretations.
  - Rewrite verbose explanations into a **1-sentence core takeaway** followed by **2–3 tight bullet points with bold lead-ins** (keeping exact domain units and evaluation figures intact).
- [ ] **1.5 Output Phase 1 Audit Report**
  - List findings as: `[File:Line] -> Current Issue (Hero / Card / Type / Copy) -> Exact Proposed Replacement`. Pause for approval before editing.

---

## Phase 2: Clean Execution (Apply Approved Fixes)
- [ ] **2.1 Tighten Hero & Header Hierarchy**
  - Replace bloated hero banners with a clean, compact title + single-line scope subtitle directly above the primary controls/KPIs.
- [ ] **2.2 Flatten Unnecessary Cards & Standardize KPI Cards**
  - Unwrap prose explanations from bordered boxes and `st.info()` callouts into clean, borderless layout sections.
  - Standardize remaining KPI metric cards (consistent padding, subtle 1px border, muted label, bold tabular number, clear unit).
- [ ] **2.3 Enforce Clean Typography CSS**
  - Apply minimal scoped CSS for clear type scale (`1rem` / `16px` body, `1.55` line-height), constrained prose width (`max-width: 70ch` on text explanations), and `font-variant-numeric: tabular-nums` on metrics/tables.
- [ ] **2.4 Tighten Explanatory Copy**
  - Replace AI-sounding prose blocks with crisp, concrete interpretations (lead with the finding, state the numbers/units, remove filler).
  - Move deep technical notes (hyperparameters, training split details) out of the main flow into a collapsed `st.expander("Methodology & Model Parameters")`.

---

## Phase 3: Verification
- [ ] Run `streamlit run app.py` and verify that existing charts, sidebar controls, and forecasting outputs work identically with zero console warnings.
- [ ] Visually check that the eye lands in order: **Title/Scope -> Key KPIs -> Forecast Chart -> Concise Takeaways** (no competing boxes or walls of text).
- [ ] Commit with Conventional Commits (`refactor(ui): simplify hero, flatten prose cards, and refine typography`).
---

# TASKS: Multi-Horizon Forecasting (6-Hour Ahead)

Target: Menambah pipeline peramalan Beijing PM2.5 dari 1-step (`HORIZON_HOURS = 1`, jam `t`) menjadi 6-step (`HORIZON_H6 = 6`, jam `t` hingga `t+5`) di `beijingpm25new.ipynb`, paket `src/beijing_pm25/`, dan UI Streamlit dengan tetap mempertahankan kode/artefak 1-jam yang sudah ada, tata letak 7-bagian `mlops-prototyping`, integritas *chronological split*, serta *zero data leakage*.
Aturan Eksekusi: Kerjakan bertahap per *Phase* dan **berhenti serta beri tahu user setiap satu Phase selesai untuk menunggu `accept`** sebelum lanjut ke Phase berikutnya.

---

## Phase 1: Isolasi Workspace & Konfigurasi *(Selesai)*
- [x] ~~Tambahkan konstanta `HORIZON_H6 = 6` pada sel `3. Configs` (`tags=["parameters"]`) di `beijingpm25new.ipynb` serta pada `configs/config.yaml` & `src/beijing_pm25/config.py` tanpa mengubah jalur default `HORIZON_HOURS = 1`.~~
- [x] ~~Siapkan direktori output terisolasi di bawah `artifacts/` untuk model dan laporan evaluasi 6-jam (`artifacts/h6/models/` dan `artifacts/h6/reports/`) agar seluruh artefak 1-jam di `artifacts/` tetap utuh dan `git status` tetap bersih sesuai kontrak `AGENTS.md`.~~

## Phase 2: Preprocessing & Target Engineering `(N, 6)` (Anti-Leakage) *(Selesai)*
- [x] ~~Pertahankan urutan eksekusi ketat **Split Dulu, Baru Imputasi Kausal & Windowing**:~~
  - ~~Train: `2010-01-02 00:00:00` s.d. `2012-12-31 23:00:00` (interpolasi linier internal Train)~~
  - ~~Validation: `2013-01-01 00:00:00` s.d. `2013-12-31 23:00:00` (*causal forward-fill*)~~
  - ~~Final Test: `2014-01-01 00:00:00` s.d. `2014-12-31 23:00:00` (*causal forward-fill*)~~
- [x] ~~Perluas fungsi `build_supervised_windows(..., lookback=24, horizon=1)` (default `1` agar *backward-compatible*) untuk mendukung `horizon=6` di masing-masing split:~~
  - ~~Input `X_df`: tetap `24 jam × 19 fitur = 456 kolom lag` (`t-24` s.d. `t-1`), mematuhi *Serving Feature Boundary* (0 fitur/target jam `t..t+5` di dalam `X_df`, tetap memanfaatkan `prev_scaled_frame` 24 jam terakhir secara kausal di awal Val & Test).~~
  - ~~Target `y_raw` & `y_scaled`: ubah menjadi matriks 2D 6 langkah (`[pm2.5[t], ..., pm2.5[t+5]]`) berdimensi `(N, 6)`.~~
  - ~~Masker observasi `is_observed`: perluas menjadi matriks boolean 2D `(N, 6)` (`[is_observed[t], ..., is_observed[t+5]]`) agar evaluasi tidak menilai hasil `ffill` sensor mati.~~
- [x] ~~Potong `5` baris terakhir (`[: -(horizon - 1)]`, yaitu jam `19:00..23:00` tiap `31 Desember`) pada setiap split secara independen sehingga target Train tidak pernah bocor ke `2013` dan Validation tidak pernah bocor ke `2014` (`Val` & `Test` masing-masing menghasilkan `8.755` jendela).~~
- [x] ~~Saring sampel latihan bersih (`train_clean_mask_h6`) hanya pada jendela dengan `is_observed_h6.all(axis=1)` dan `max_window_gap <= MAX_ALLOWED_TRAIN_GAP` (`24` jam) agar model tidak belajar dari garis interpolasi panjang.~~
- [x] ~~Perbarui helper `inverse_pm25` agar mendukung bentuk 1D `(N,)` maupun 2D `(N, 6)` menggunakan `target_scaler` yang di-*fit* murni pada Train, lalu verifikasi ketat dengan `assert` (`X_train_h6_df.shape[1] == 456`, `y_train_h6.shape[1] == 6`, `0 NaN`, dan tidak ada timestamp target yang melompat lintas tahun).~~

## Phase 3: Penyesuaian Baseline & Model ML Tabular (`sklearn.pipeline.Pipeline`) *(Selesai)*
- [x] ~~**Naive Persistence Baseline (`H=6`):** Ulang nilai aktual/kausal terakhir `pm2.5[t-1]` sebanyak 6 kolom (`np.tile(y_t_minus_1[:, None], (1, 6))`) sebagai prediksi datar untuk `H+1` s.d. `H+6`.~~
- [x] ~~**DummyMean Baseline (`H=6`):** Latih `DummyRegressor(strategy="mean")` di dalam `Pipeline` pada `y_train_h6` `(N_train, 6)` sebagai batas kontrol rata-rata Train.~~
- [x] ~~**Linear & Tree Models (Native Multi-Output di dalam `Pipeline`):**~~
  - ~~Latih `Ridge(**RIDGE_PARAMS)`, `DecisionTreeRegressor(**DT_PARAMS)`, dan `RandomForestRegressor(**RF_PARAMS)` langsung menggunakan `X_train_h6_df` `(N_train, 456)` dan `y_train_h6` `(N_train, 6)`.~~
- [x] ~~**Gradient Boosting (Wrapped Multi-Output di dalam `Pipeline`):**~~
  - ~~Bungkus `HistGradientBoostingRegressor(**HGB_PARAMS)` dengan `sklearn.multioutput.MultiOutputRegressor(..., n_jobs=-1)` sebagai tahap `"regressor"` di dalam `Pipeline` untuk melatih 6 model spesialis (`H+1`..`H+6`) secara paralel.~~
- [x] ~~Catat run `H=6` ke SQLite MLflow (`sqlite:///mlflow.db`) dan simpan seluruh `Pipeline` terlatih beserta bundel `hourly_preprocessor` (`MinMaxScaler` + `OneHotEncoder`) dan `target_scaler` ke `artifacts/h6/models/`.~~

## Phase 4: Penyesuaian `TimesFM v3.0` Multi-Horizon (Eksekusi Inferensi via Google Colab Runtime GPU T4) *(Selesai)*
- [x] ~~Gunakan `TimesFM3Forecaster` (`google/timesfm-3.0-pytorch`) dengan `context_len=512` dan argumen `horizon=6` pada `forecaster.predict_batch(..., horizon=6, return_quantiles=True, make_positive=True, use_znorm=True)`.~~
- [x] ~~**Audit Kovariat Masa Depan (100% Anti-Leakage sesuai API `TimesFM3Forecaster`):**~~
  - ~~*Varian Univariat Zero-Shot (`H=6`):* `include_covariates=False`, murni histori `pm2.5` sepanjang `512` jam (`t-512` s.d. `t-1`).~~
  - ~~*Opsi A — Kovariat Kausal Penuh (Strict No-Leakage):* `past_only_covariates` berukuran `(12, 512)` untuk 12 fitur cuaca & arah angin historis s.d. `t-1` + `past_future_covariates` berukuran `(4, 518)` khusus 4 fitur siklus kalender deterministik (`hour_sin`, `hour_cos`, `month_sin`, `month_cos`) sepanjang `512 + 6 = 518` langkah.~~
  - ~~*Opsi B — Oracle Upper-Bound:* Dikecualikan atas keputusan user demi menjaga protokol 100% *zero data leakage*.~~
- [x] ~~Siapkan skrip/notebook mandiri (`colab_timesfm3_h6_t4.ipynb`) yang siap dijalankan di **Google Colab Runtime GPU T4** untuk mengekspor prediksi `(8755, 6)` + kuantil `P10`/`P90` Validation (2013) dan Test (2014) ke file Parquet di `artifacts/h6/`, lalu muat dan verifikasi dimensi `(8755, 6)` di proyek lokal.~~

## Phase 5: Evaluasi Per-Horizon (`H+1..H+6`) & Pembaruan UI Streamlit (`streamlit_app.py`) *(Selesai)*
- [x] ~~Perbarui fungsi evaluasi di notebook & `src/beijing_pm25/domain/metrics.py` untuk menghitung metrik regresi (`MAE`, `RMSE`, `MedAE`, `R²`, `sMAPE`, `Skill_vs_Naive`) serta metrik peringatan dini EPA (`6-Class Acc`, `Alarm >150 Acc & F1`) dengan menyaring `is_observed_h6[:, k] == True` pada dua level:~~
  - ~~**Per-Horizon:** Skor terpisah untuk `H+1`, `H+2`, `H+3`, `H+4`, `H+5`, dan `H+6` (kurva degradasi akurasi seiring bertambahnya jarak waktu ramalan).~~
  - ~~**Agregat Multi-Horizon:** Rata-rata keseluruhan 6 jam ke depan.~~
- [x] ~~Ekspor tabel metrik perbandingan (CSV/JSON) dan lintasan prediksi Test 2014 (Parquet) ke `artifacts/h6/reports/` agar dibaca langsung oleh UI Streamlit tanpa inferensi ulang.~~
- [x] ~~Perbarui komponen pada `src/beijing_pm25/web/` (`state.py`, `charts.py`, `pages/`) yang dijalankan melalui `uv run streamlit run streamlit_app.py`:~~
  - ~~Tambahkan *selector/toggle* mode ramalan (`1 Jam (t)` vs `6 Jam (t s.d. t+5)`) dengan tetap mempertahankan `@st.cache_resource` lazy-loading per model.~~
  - ~~Tambahkan grafik lintasan ramalan *fan/trajectory* 6 titik ke depan (garis putus-putus + pita kuantil `P10–P90` untuk TimesFM) bersanding dengan garis aktual PM2.5 dan garis ambang bahaya EPA.~~
  - ~~Tambahkan tabel dan grafik perbandingan kurva degradasi error (`MAE` & `RMSE`) dari `H+1` sampai `H+6` antar-model.~~

## Phase 6: Verifikasi Akhir & Kesiapan Rilis *(Selesai — Menunggu Instruksi Commit)*
- [x] ~~Lakukan *sanity check* end-to-end pada Validation (2013) dan Final Test (2014): pastikan `H=1` dan `H=6` sama-sama berjalan bersih, bebas kebocoran scaler/imputasi/kovariat, dan hasil `H+1` konsisten dengan benchmark 1-jam.~~
- [x] ~~Jalankan validasi kualitas paket sesuai `AGENTS.md`: eksekusi penuh `beijingpm25new.ipynb` dari atas ke bawah, `uv run ruff format --check`, `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest`, dan `uv build`.~~
- [ ] Rapikan kode dan tunggu instruksi eksplisit user sebelum melakukan `git commit` bertahap (`feat(pipeline): support 6-hour multi-horizon target windowing`, `feat(ui): add 6-hour forecast trajectory and horizon degradation charts`).
