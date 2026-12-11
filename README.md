# Peramalan Konsentrasi PM2.5 Beijing (CRISP-DM × MLOps)

Proyek peramalan deret waktu (*1-step-ahead hourly forecasting*) konsentrasi **PM2.5** di Beijing (`2010–2014`) yang menggabungkan metodologi **CRISP-DM** dengan standar rekayasa **MLOps** (`uv`, `pyproject.toml`, `scikit-learn` Pipelines bebas *data leakage*, dan MLflow SQLite tracking).

## Model yang Dibandingkan
1. **Naive Persistence Baseline** ($\hat{y}_t = y_{t-1}$) & **Dummy Mean Regressor**
2. **Ridge Regression** (`sklearn.linear_model.Ridge`)
3. **Decision Tree Regressor** (`sklearn.tree.DecisionTreeRegressor`)
4. **Random Forest Regressor** (`sklearn.ensemble.RandomForestRegressor`)
5. **HistGradientBoosting Regressor** (`sklearn.ensemble.HistGradientBoostingRegressor`)
6. **TimesFM v3.0** (`google/timesfm-3.0-pytorch` — *Zero-Shot Time-Series Foundation Model* dari Google Research)

## Struktur Repositori
- `beijingpm25new.ipynb` — Notebook utama eksperimen CRISP-DM berstandar `mlops-prototyping` (7 bagian linier).
- `PRSA_data_2010.1.1-2014.12.31.csv` — Dataset pengukuran PM2.5 & meteorologi Beijing per jam (43.824 baris).
- `TASKS.md` — Peta jalan dan daftar tugas kronologis proyek.
- `src/beijing_pm25/` — Paket Python proyek (siap menampung fungsi `export` dari notebook).
- `tests/` — Pengujian otomatis `pytest`.
- `pyproject.toml` & `uv.lock` — Definisi proyek (PEP 621 / PEP 639 / PEP 735) dan pengunci dependensi `uv`.
- `mise.toml` — Definisi *task runner* standar (`install`, `format`, `check`, `test`, `build`, `all`).

## Instalasi & Penggunaan (`uv`)

```powershell
# 1. Sinkronisasi virtual environment (.venv) beserta grup notebook & dev
uv sync --all-groups

# 2. (Opsional saat masuk eksperimen TimesFM v3.0) Instal ekstra PyTorch + TimesFM v3.0
uv sync --all-groups --extra timesfm
uv pip install git+https://github.com/google-research/timesfm.git

# 3. Menjalankan pemeriksaan kualitas kode & pengujian
uv run ruff format --check src tests
uv run ruff check src tests
uv run ty check src
uv run pytest
```

> Bila `mise` terpasang di sistem, seluruh gerbang kualitas di atas dapat dijalankan dengan satu perintah: `mise run all`.
