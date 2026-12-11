# AGENTS.md — Panduan Kontrak Proyek untuk AI Agent

## Gambaran Proyek
Repositori ini adalah proyek **CRISP-DM × MLOps** untuk memprediksi konsentrasi **PM2.5 per jam di Beijing** (`PRSA_data_2010.1.1-2014.12.31.csv`) pada data **Test (2014)**, membandingkan *Naive Baseline*, empat `sklearn.pipeline.Pipeline` (`Ridge`, `DecisionTreeRegressor`, `RandomForestRegressor`, `HistGradientBoostingRegressor`), dan *Foundation Model* **`TimesFM v3.0`** (`google/timesfm-3.0-pytorch`).

## Toolchain & Perintah Utama
- **Runtime**: Python `>=3.12` (dipin ke `3.14` di `.python-version`, dikelola penuh oleh `uv` di `.venv/`).
- **Sinkronisasi Dependensi**: `uv sync --all-groups` (tambahkan `--extra timesfm` saat menjalankan PyTorch / TimesFM v3.0).
- **Format Kode**: `uv run ruff format src tests beijingpm25new.ipynb`
- **Lint & Type Check**: `uv run ruff check src tests` dan `uv run ty check src`
- **Unit Tests**: `uv run pytest`
- **Build Paket**: `uv build`
- **Task Runner (`mise.toml`)**: Mendefinisikan `install`, `format`, `check`, `test`, `build`, dan `all` (jalankan langsung via `uv run ...` bila binary `mise` tidak dipasang di host).

## Konvensi Wajib & Pencegahan Data Leakage
1. **Struktur Notebook (`mlops-prototyping`)**: Pertahankan 7 bagian linier di `beijingpm25new.ipynb`: `1. Title & Purpose` -> `2. Imports` -> `3. Configs` -> `4. Datasets` -> `5. Analysis / EDA` -> `6. Modeling` -> `7. Evaluations`.
2. **Bebas Magic Numbers**: Seluruh konstanta, tanggal batas split, seed (`RANDOM_STATE = 42`), dan hiperparameter harus didefinisikan di sel `Configs` (bertag `parameters`).
3. **Zero Data Leakage**:
   - Pembagian kronologis wajib dilakukan sebelum transformasi berbasis statistik: **Train (`2010-01-02`..`2012-12-31`)**, **Validation (`2013`)**, **Test (`2014`)**.
   - Dilarang melakukan interpolasi linier pada Validation/Test (gunakan *causal forward-fill* hanya untuk kontinuitas input *lag*).
   - Evaluasi metrik pada Validation dan Test **wajib** disaring menggunakan `val_eval_mask` / `test_eval_mask` (`is_observed == True`).
   - Patuhi *Serving Feature Boundary*: matriks fitur `X_*_df` tidak boleh memuat target jam ke-$t$.
4. **Pelacakan Eksperimen**: Gunakan SQLite backend `sqlite:///mlflow.db` (jangan gunakan *file store* `mlruns/` lama).
5. **Git Safety**: Jangan pernah melakukan `git commit`, `git push`, atau mengubah pengaturan remote tanpa izin eksplisit pengguna.

## Definition of Done
- Seluruh sel `beijingpm25new.ipynb` berjalan bersih dari atas ke bawah (*Restart Kernel & Run All*) tanpa error.
- `uv run ruff check src tests`, `uv run ty check src`, `uv run pytest`, dan `uv build` lulus tanpa error.
- `git status` bersih dari artefak sementara (`.venv/`, `.cache/`, `mlflow.db`, `dist/`).
