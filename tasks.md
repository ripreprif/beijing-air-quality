# Daftar Tugas Proyek CRISP-DM × `mlops-prototyping`: Peramalan PM2.5 Beijing (`tasks.md`)

Dokumen ini menyusun rencana kerja lengkap dan kronologis yang menggabungkan metodologi **CRISP-DM** dengan standar rekayasa notebook dari skill **`mlops-prototyping`** untuk meramalkan konsentrasi **PM2.5 1 jam ke depan ($t$)** pada data **Test (2014)** menggunakan **Naive/Dummy Baseline**, **4 Pipeline `scikit-learn` (`Ridge`, `DecisionTree`, `RandomForest`, `HistGradientBoosting`)**, dan **Foundation Model `TimesFM v3.0` dari Google Research**.

---

## Pemetaan Tata Letak Baku `mlops-prototyping` di `beijingpm25new.ipynb`

| Bagian Notebook (`mlops-prototyping`) | Padanan Tahap CRISP-DM | Tag Sel & Standar Teknis | Status |
| :--- | :--- | :--- | :---: |
| **1. Title & Purpose** | 1. Business Understanding | Tujuan bisnis peringatan dini, tujuan regresi, & batasan data | ✅ Selesai |
| **2. Imports** | — (Standar Rekayasa) | Pengelompokan *stdlib*, *third-party*, `sklearn` Pipeline, & MLflow | ✅ Selesai |
| **3. Configs** | — (Standar Rekayasa) | Tag `parameters`; `RANDOM_STATE = 42`, `pathlib.Path`, konstanta & toggle | ✅ Selesai |
| **4. Datasets** | 3. Data Preparation | Tag `export`; fungsi modular, *split-first*, `ColumnTransformer`, `Pipeline(memory=...)`, & *Serving Feature Boundary* | ✅ Selesai |
| **5. Analysis (EDA)** | 2. Data Understanding | Ringkasan audit data, korelasi Spearman khusus *Train*, & visualisasi target | ✅ Selesai |
| **6. Modeling** | 4. Modeling | Cetak biru `candidate_pipelines` siap tersedia; lanjut *tuning*, MLflow SQLite, & `TimesFM v3.0` | ⏳ Siap Jalan |
| **7. Evaluations** | 5. Evaluation & 6. Deployment | Fungsi `compute_forecast_metrics()` & *Naive Baseline* sudah aktif; lanjut komparasi 6 model & SHAP | ⏳ Siap Jalan |

---

## Kronologi Detail Tahapan Kerja

### Tahap A: Fondasi Notebook Berstandar `mlops-prototyping` *(Selesai)*

- [x] **A.1 Struktur 7 Bagian Linier**: Merapikan `beijingpm25new.ipynb` menjadi alur `Title & Purpose -> Imports -> Configs -> Datasets -> Analysis (EDA) -> Modeling -> Evaluations` tanpa kehilangan seluruh narasi *Business Understanding* dan *Data Understanding*.
- [x] **A.2 Hoisted Configuration (`Configs`)**:
  - Memindahkan seluruh *magic numbers* ke sel `Configs` bertag `parameters` (`RANDOM_STATE = 42`, `LOOKBACK_HOURS = 24`, `MAX_ALLOWED_TRAIN_GAP = 24`, `TS_CV_SPLITS = 5`, `TIMESFM_CONTEXT_LEN = 512`, `EPA_UNHEALTHY_THRESHOLD = 150.0`, serta kamus hiperparameter `RIDGE_PARAMS`, `DT_PARAMS`, `RF_PARAMS`, `HGB_PARAMS`).
  - Mengonfigurasi `pathlib.Path` relatif terhadap *root* proyek (`DATA_PATH`, `CACHE_DIR`, `ARTIFACTS_DIR`) serta URI pelacakan eksperimen berbasis SQLite (`MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"`).
- [x] **A.3 Pembersihan Data, Rekayasa Fitur, & Split Sebelum Transformasi (`Datasets`)**:
  - Membungkus proses pemuatan dan pembersihan anomali ke fungsi modular bertag `export` (`load_and_clean_raw_data`, `engineer_deterministic_features`, `split_chronologically`, `impute_pm25_causally`).
  - Menghapus 24 jam pertama (`2010-01-01`), memperbaiki `DEWP > TEMP` (`1` baris), mengubah `pm2.5 == 0` (`2` baris) menjadi `NaN`, dan menyimpan masker observasi asli `is_observed`.
  - Membagi data secara kronologis tanpa *shuffle* menjadi **Train (`2010–2012`: `26.280` jam)**, **Validation (`2013`: `8.760` jam)**, dan **Test (`2014`: `8.760` jam)** + menyiapkan `TimeSeriesSplit(n_splits=5)`.
- [x] **A.4 `ColumnTransformer`, `Pipeline` Caching, & *Serving Feature Boundary***:
  - Membangun `build_hourly_preprocessor()` dengan `ColumnTransformer` (`SimpleImputer` + `MinMaxScaler` untuk 15 fitur numerik; `SimpleImputer` + `OneHotEncoder` untuk 4 kategori `cbwd` $\rightarrow$ total `19` fitur/jam) yang di-`fit` **hanya pada Train**.
  - Membentuk DataFrame fitur 2D bernama eksplisit (`X_train_df` `(23967, 456)`, `X_val_df` `(8760, 456)`, `X_test_df` `(8760, 456)`) yang hanya memuat kolom lag `t-24..t-1` (mematuhi *Serving Feature Boundary* — bebas kolom target jam ke-$t$).
  - Membungkus kelima estimator `scikit-learn` menggunakan `make_tabular_model_pipeline()` dengan `memory=str(CACHE_DIR)`.
- [x] **A.5 Verifikasi *Top-to-Bottom* & Tolok Ukur Awal**:
  - Menjalankan seluruh sel dari atas ke bawah tanpa *error* (`0` `NaN`) dan mencatat papan peringkat awal **Naive Persistence Baseline ($y_{t-1}$)** pada observasi sensor asli:
    - **Validation (2013)**: `MAE = 13,210 µg/m3`, `RMSE = 24,522 µg/m3`, `R2 = 0,9162`, `Alert_Acc_>150 = 96,17%`.
    - **Test (2014)**: `MAE = 11,961 µg/m3`, `RMSE = 22,135 µg/m3`, `R2 = 0,9361`, `Alert_Acc_>150 = 96,95%`.

---

### Tahap B: Penyiapan Lingkungan (`uv` + MLflow SQLite + `TimesFM v3.0`) *(Berikutnya)*

- [ ] **B.1 Penyiapan Lingkungan & Paket Pendukung**:
  - Menginstal `mlflow` agar pelacakan eksperimen otomatis ke `sqlite:///mlflow.db` (`ENABLE_MLFLOW = True` di sel `Configs`) aktif sesuai standar `mlops-prototyping`.
  - Menginstal `torch`, `huggingface_hub`, serta paket resmi `timesfm` / `timesfm3` dari repositori `google-research/timesfm` (disarankan menggunakan environment terkelola `uv` / `.venv` dengan `ipykernel`).
- [ ] **B.2 Verifikasi Checkpoint & Protokol Peramalan Adil `TimesFM v3.0`**:
  - Menguji pemuatan bobot `google/timesfm-3.0-pytorch` dan menyiapkan penyimpanan *cache* prediksi di `artifacts/` (`.parquet`/`.npy`) agar inferensi 8.760 jam tidak perlu diulang saat notebook dijalankan ulang.
  - Menyusun fungsi pembentuk *rolling context* dari `continuous_causal_df` (panjang konteks `TIMESFM_CONTEXT_LEN = 512` jam s.d. $t-1$, `horizon = 1`) sehingga `TimesFM v3.0` meramal jam ke-$t$ tanpa bocoran cuaca aktual pada jam ke-$t$ (*fair comparison* dengan keempat `Pipeline` `scikit-learn`).

---

### Tahap C: Modeling — Pelatihan, Tuning, & Pelacakan Eksperimen (Bagian 6 Notebook)

Seluruh *hyperparameter tuning* dilakukan menggunakan `TimeSeriesSplit` pada `X_train_df` dan/atau seleksi pada **Validation (2013)** (`val_eval_mask`: `8.678` jam asli), serta dicatat ke `sqlite:///mlflow.db` menggunakan `mlflow.sklearn.autolog()` / pencatatan metrik kustom.

- [ ] **C.1 Baseline Models (`Naive Persistence` & `DummyMean` Pipeline)**:
  - Menjalankan `candidate_pipelines["DummyMean"]` dan menyandingkannya dengan `Naive Persistence` ($y_{t-1}$) sebagai dua garis batas bawah (*sanity check* pembelajaran model).
- [ ] **C.2 Eksperimen `Ridge Regression` Pipeline**:
  - Menguji variasi `regressor__alpha` (`[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]`) serta membandingkan pelatihan pada target skala asli (`y_train`) vs skala logaritmik (`y_train_log` + `inverse_log_pm25`) di Validation (2013).
- [ ] **C.3 Eksperimen `DecisionTreeRegressor` Pipeline**:
  - Men-*tuning* `regressor__max_depth` (`[5, 8, 10, 14]`) dan `regressor__min_samples_leaf` (`[10, 25, 50, 100]`) dengan `random_state=RANDOM_STATE` di Validation (2013) untuk mencegah *overfitting* pohon tunggal.
- [ ] **C.4 Eksperimen `RandomForestRegressor` Pipeline**:
  - Men-*tuning* `regressor__n_estimators` (`200–300`), `regressor__max_depth` (`[12, 18, 24, None]`), `regressor__min_samples_leaf` (`[5, 10, 20]`), dan `regressor__max_features` (`['sqrt', 0.3, 0.5]`) di Validation (2013).
- [ ] **C.5 Eksperimen `HistGradientBoostingRegressor` Pipeline**:
  - Men-*tuning* `regressor__loss` (`squared_error`, `absolute_error`, `poisson`), `regressor__learning_rate` (`[0.03, 0.05, 0.1]`), `regressor__max_leaf_nodes` (`[31, 63, 127]`), `regressor__min_samples_leaf` (`[20, 50]`), dan `regressor__l2_regularization` di Validation (2013).
- [ ] **C.6 Eksperimen *Zero-Shot* `TimesFM v3.0` (`google/timesfm-3.0-pytorch`)**:
  - Mengevaluasi dua mode di Validation (2013):
    1. **Univariate Zero-Shot** (hanya histori `pm2.5` s.d. $t-1$).
    2. **Native Covariates Zero-Shot** (histori `pm2.5` + kovariat cuaca/angin masa lalu s.d. $t-1$ + kovariat kalender siklikal jam & bulan).
  - Memilih konfigurasi `TIMESFM_CONTEXT_LEN` terbaik (`168` vs `512` jam) lalu menjalankan inferensi penuh pada **Test (2014)** beserta ekstraksi kuantil probabilistik (P10–P90).
- [ ] **C.7 Inferensi Final Seluruh Model Terbaik pada Test Set (2014)**:
  - Membekukan konfigurasi terbaik tiap model dari Validation (2013) dan menghasilkan ramalan skala asli ($\mu\text{g/m}^3$) untuk `8.760` jam Test (2014).

---

### Tahap D: Evaluations & Visualization (Bagian 7 Notebook)

Seluruh evaluasi akhir pada Test (2014) dihitung melalui `compute_forecast_metrics(..., eval_mask=test_eval_mask)` pada **`8.661` jam observasi sensor asli**.

- [ ] **D.1 Papan Peringkat Komprehensif (*Final Leaderboard*)**:
  - Menyusun tabel perbandingan ke-6 model berdasarkan **MAE, RMSE, MedAE, $R^2$, sMAPE (%), Skill vs Naive (%)**, serta waktu latih & latensi inferensi.
- [ ] **D.2 Evaluasi Peringatan Dini Kualitas Udara (6 Kategori EPA & Alarm Bahaya)**:
  - Memetakan prediksi dan nilai aktual ke 6 kategori EPA serta alarm biner (`PM2.5 > 150 µg/m3`), lalu menyajikan **Classification Accuracy (%), Precision, Recall, F1-Score**, dan visualisasi **Confusion Matrix**.
- [ ] **D.3 Visualisasi Standar `mlops-prototyping`**:
  - **Regression Diagnostics**: Plot deret waktu *Actual vs Predicted* (termasuk pita ketidakpastian kuantil `TimesFM v3.0` pada episode polusi musim dingin 2014), *Scatter Plot Actual vs Predicted*, serta *Residual Plot* per arah/kecepatan angin dan musim.
  - **Feature Importance & Interpretabilitas**: Visualisasi `feature_importances_` / koefisien `Ridge` (atau nilai SHAP pada model pohon terbaik) menggunakan nama kolom lag eksplisit (`pm2.5_lag01h`, `wind_speed_lag01h`, `DEWP_lag01h`, dst.).
- [ ] **D.4 Uji Statistik & Kesimpulan Rekomendasi Produksi**:
  - Menguji signifikansi selisih error antarmodel peringkat teratas (*Wilcoxon / Diebold-Mariano test*).
  - Menyimpan model/pipeline pemenang dan tabel hasil prediksi ke `ARTIFACTS_DIR`, memastikan seluruh notebook lulus *Self-Correction Checklist* `mlops-prototyping` (*Restart Kernel and Run All* bersih tanpa error), dan merumuskan kesimpulan akhir CRISP-DM.
