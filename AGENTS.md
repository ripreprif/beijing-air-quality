# AGENTS.md — Panduan Kontrak Proyek untuk AI Agent

## Gambaran Proyek
Repositori ini adalah proyek **CRISP-DM × MLOps** untuk memprediksi konsentrasi **PM2.5 per jam di Beijing** (`PRSA_data_2010.1.1-2014.12.31.csv`) pada data **Test (2014)**, membandingkan *Naive Baseline*, empat `sklearn.pipeline.Pipeline` (`Ridge`, `DecisionTreeRegressor`, `RandomForestRegressor`, `HistGradientBoostingRegressor`), dan *Foundation Model* **`TimesFM v3.0`** (`google/timesfm-3.0-pytorch`).

## Arsitektur Paket (`mlops-industrialization` — `src/` Layout)
- `configs/config.yaml` & `src/beijing_pm25/config.py`: Konfigurasi terpisah dari kode, di-parse dengan `OmegaConf` (mendukung CLI dotlist `--set`) dan divalidasi ketat dengan skema `Pydantic` (`AppConfig`).
- `src/beijing_pm25/domain/` (**Pure Layer — Bebas I/O**): Fungsi deterministik murni dan `@dataclass(frozen=True)` untuk pembersihan sensor, rekayasa 19 fitur, *sliding window* 456 kolom lag (`features.py`), konstruksi `Pipeline` & klasifikasi 6 kategori EPA (`models.py`), serta perhitungan metrik & diagnosis rezim polusi (`metrics.py`). Dilarang membaca/menulis file atau koneksi DB di lapisan ini.
- `src/beijing_pm25/io/` (**Impure Layer — OOP Side-Effects**): `DatasetRepository` & `ArtifactRepository` (`repositories.py`) untuk baca/tulis CSV, Parquet, Joblib, serta `MLflowTrackingService` (`tracking.py`) berbasis SQLite `sqlite:///mlflow.db` dengan siklus eksplisit `start()`/`stop()`.
- `src/beijing_pm25/application/` (**Orchestration Layer**): `TrainingOrchestrator` (`training_pipeline.py`) dan `EarlyWarningInferenceService` (`inference_service.py`) yang menghubungkan `domain` + `io` sebagai mesin siap colok ke CLI, Web UI, atau REST API.
- `src/beijing_pm25/scripts.py`: Entrypoint CLI resmi `beijing-pm25` (`train`, `leaderboard`, `inspect`, `predict`).
- `src/beijing_pm25/web/` + `streamlit_app.py` (**Presentation Layer — Streamlit**): `state.py` (lazy loading `@st.cache_resource` per model dari `artifacts/models/*.joblib`), `charts.py` (seluruh grafik Plotly), `ui.py` (badge EPA & CSS), `pages/` (4 halaman), `app.py` (`run_app()` + `st.navigation`). `st.set_page_config` hanya boleh dipanggil di dalam `run_app()`. Jalankan: `uv run streamlit run streamlit_app.py` (butuh `--extra web`).

## Toolchain & Perintah Utama
- **Runtime**: Python `>=3.12` (dipin ke `3.14` di `.python-version`, dikelola penuh oleh `uv` di `.venv/`).
- **Sinkronisasi Dependensi**: `uv sync --all-groups` (tambahkan `--extra timesfm` untuk PyTorch + TimesFM v3.0).
- **CLI Aplikasi**:
  - `uv run beijing-pm25 leaderboard`
  - `uv run beijing-pm25 inspect --start 2014-10-07 --end 2014-10-12`
  - `uv run beijing-pm25 predict --timestamp "2014-02-25 00:00:00"`
  - `uv run beijing-pm25 train`
- **Format Kode**: `uv run ruff format src tests beijingpm25new.ipynb`
- **Lint & Type Check**: `uv run ruff check src tests` dan `uv run ty check src`
- **Unit Tests**: `uv run pytest`
- **Build Paket**: `uv build`

## Konvensi Wajib & Pencegahan Data Leakage
1. **Tanpa Efek Samping Saat Import**: `import beijing_pm25` (dan submodulnya) tidak boleh menjalankan training, membaca data, atau membuka koneksi MLflow pada waktu *import*.
2. **Struktur Notebook (`mlops-prototyping`)**: Pertahankan 7 bagian linier di `beijingpm25new.ipynb`: `1. Title & Purpose` -> `2. Imports` -> `3. Configs` -> `4. Datasets` -> `5. Analysis / EDA` -> `6. Modeling` -> `7. Evaluations`.
3. **Bebas Magic Numbers**: Konstanta berada di `configs/config.yaml` (untuk paket `src/`) dan di sel `Configs` bertag `parameters` (untuk notebook).
4. **Zero Data Leakage**:
   - Pembagian kronologis wajib dilakukan sebelum transformasi berbasis statistik: **Train (`2010-01-02`..`2012-12-31`)**, **Validation (`2013`)**, **Test (`2014`)**.
   - Dilarang melakukan interpolasi linier pada Validation/Test (gunakan *causal forward-fill* hanya untuk kontinuitas input *lag*).
   - Evaluasi metrik pada Validation dan Test **wajib** disaring menggunakan `is_observed == True`.
   - Patuhi *Serving Feature Boundary*: matriks fitur `X_*_df` tidak boleh memuat target jam ke-$t$.
5. **Pelacakan Eksperimen**: Gunakan SQLite backend `sqlite:///mlflow.db` (jangan gunakan *file store* `mlruns/` lama).
6. **Git Safety**: Jangan pernah melakukan `git commit`, `git push`, atau mengubah pengaturan remote tanpa izin eksplisit pengguna.

## Definition of Done
- Seluruh sel `beijingpm25new.ipynb` berjalan bersih dari atas ke bawah tanpa error.
- `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest`, dan `uv build` lulus tanpa error.
- `git status` bersih dari artefak sementara (`.venv/`, `.cache/`, `mlflow.db`, `dist/`, `artifacts/`).
