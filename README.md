# Peramalan Konsentrasi PM2.5 Beijing (CRISP-DM × MLOps)

Proyek peramalan deret waktu (*1-step-ahead hourly forecasting*) konsentrasi **PM2.5** di Beijing (`2010–2014`) yang menggabungkan metodologi **CRISP-DM** dengan standar rekayasa **MLOps** (`uv`, `pyproject.toml`, arsitektur paket `domain/io/application` berkonfigurasi `OmegaConf + Pydantic`, `scikit-learn` Pipelines bebas *data leakage*, dan MLflow SQLite tracking).

## Model yang Dibandingkan
1. **Naive Persistence Baseline** ($\hat{y}_t = y_{t-1}$) & **Dummy Mean Regressor**
2. **Ridge Regression** (`sklearn.linear_model.Ridge`)
3. **Decision Tree Regressor** (`sklearn.tree.DecisionTreeRegressor`)
4. **Random Forest Regressor** (`sklearn.ensemble.RandomForestRegressor`)
5. **HistGradientBoosting Regressor** (`sklearn.ensemble.HistGradientBoostingRegressor`)
6. **TimesFM v3.0** (`google/timesfm-3.0-pytorch` — *Zero-Shot Time-Series Foundation Model* dari Google Research)

## Struktur Repositori
- `beijingpm25new.ipynb` — Notebook eksperimen CRISP-DM berstandar `mlops-prototyping` (7 bagian linier lengkap dengan visualisasi terpisah).
- `configs/config.yaml` — Konfigurasi terpusat (`OmegaConf` + validasi skema `Pydantic`).
- `src/beijing_pm25/` — Paket Python terindustrialisasi (`mlops-industrialization`):
  - `config.py` — Skema validasi konfigurasi `Pydantic` & loader `OmegaConf`.
  - `domain/` — Logika bisnis murni bebas I/O (`features.py`, `models.py`, `metrics.py`).
  - `io/` — Repositori file CSV/Parquet/Joblib (`repositories.py`) & layanan SQLite MLflow (`tracking.py`).
  - `application/` — Orkestrasi pelatihan (`training_pipeline.py`) & mesin inferensi peringatan dini (`inference_service.py`).
  - `scripts.py` — Entrypoint CLI resmi `beijing-pm25`.
- `tests/` — Rangkaian pengujian otomatis `pytest` (konfigurasi, domain anti-leakage, I/O, layanan inferensi, dan CLI).
- `TASKS.md` & `tahapan.md` — Peta jalan proyek dan rangkuman penjelasan tahapan/hasil.

## Instalasi & Penggunaan (`uv`)

```powershell
# 1. Sinkronisasi virtual environment (.venv) beserta grup notebook, dev, dan TimesFM v3.0
uv sync --all-groups --extra timesfm

# 2. Menjalankan CLI aplikasi hasil industrialisasi (beijing-pm25)
uv run beijing-pm25 leaderboard
uv run beijing-pm25 inspect --start 2014-10-07 --end 2014-10-12
uv run beijing-pm25 predict --timestamp "2014-02-25 00:00:00"
uv run beijing-pm25 train

# 3. Menjalankan pemeriksaan gerbang kualitas kode & pengujian
uv run ruff format --check src tests beijingpm25new.ipynb
uv run ruff check src tests
uv run ty check src
uv run pytest
uv build
```

## Aplikasi Web Streamlit (Deployment)

Aplikasi 4 halaman (`Beranda`, `Penjelasan Data & EDA`, `Tentang Model & Evaluasi`, `Uji Coba Ramal`) berada di `src/beijing_pm25/web/` dengan entrypoint `streamlit_app.py`.

```powershell
# 1. Pasang dependensi web (streamlit + plotly)
uv sync --all-groups --extra timesfm --extra web

# 2. (Sekali saja) hasilkan artefak per-model untuk lazy loading di artifacts/models/
uv run beijing-pm25 train

# 3. Jalankan aplikasi, lalu buka http://localhost:8501
uv run streamlit run streamlit_app.py
```

- **Lazy loading**: setiap model dimuat ke RAM (`@st.cache_resource`) hanya saat dipilih di menu *Uji Coba Ramal*; status RAM tampil di sidebar.
- **TimesFM v3.0**: skenario historis memakai cache Parquet (0 MB RAM); bobot PyTorch 1,32 GB hanya dimuat jika dicentang pada simulasi *What-If*.
