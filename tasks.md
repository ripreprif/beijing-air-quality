# Daftar Tugas Proyek CRISP-DM: Peramalan PM2.5 Beijing (`tasks.md`)

Dokumen ini menyusun rencana kerja lengkap dan kronologis berdasarkan kerangka **CRISP-DM** untuk memprediksi dan membandingkan akurasi peramalan konsentrasi **PM2.5 per jam (`1-step-ahead` / $t$)** pada data **Test (2014)** menggunakan **Naive Baseline**, **4 Model Machine Learning Klasik (`scikit-learn`)**, dan **Foundation Model `TimesFM v3.0` dari Google Research**.

---

## Ringkasan Status Saat Ini

- [x] **Tahap 1 — Business Understanding**: Selesai didokumentasikan di `beijingpm25new.ipynb`.
- [x] **Tahap 2 — Data Understanding**: Selesai dieksplorasi (distribusi, *missing gap*, autokorelasi, korelasi cuaca, dan anomali sensor).
- [x] **Tahap 3 — Data Preparation**: Selesai disempurnakan bebas *data leakage* (19 fitur, *chronological split* Train/Val/Test, imputasi kausal, *scaling* murni di Train, serta pembentukan matriks `2D` & `3D`).
- [ ] **Tahap 3B — Penyiapan Adaptor Konteks Khusus TimesFM v3.0**: Menyiapkan aliran deret waktu panjang (*long context*) + kovariat untuk *zero-shot inference* `TimesFM v3.0`.
- [ ] **Tahap 4 — Modeling**: Pelatihan, *tuning* di Validation (2013), dan peramalan dari ke-6 model pembanding.
- [ ] **Tahap 5 — Evaluation**: Komparasi metrik regresi ($\mu\text{g/m}^3$), akurasi peringatan dini kategori EPA, uji statistik residual, dan visualisasi diagnostik pada Test (2014).
- [ ] **Tahap 6 — Deployment & Pelaporan Akhir**: Penyimpanan artefak model terbaik, simulasi fungsi peringatan dini, dan kesimpulan CRISP-DM.

---

## Kronologi Detail Tahapan Kerja

### Fase 1: Business Understanding *(Selesai)*
- [x] **1.1** Mendefinisikan masalah bisnis: sistem peringatan dini polusi udara PM2.5 per jam di Beijing berdasarkan faktor cuaca dan riwayat polusi.
- [x] **1.2** Menentukan tujuan *data mining*: regresi deret waktu (*time-series forecasting* 1 jam ke depan) dalam satuan $\mu\text{g/m}^3$ serta pemetaan ke kategori kualitas udara EPA.
- [x] **1.3** Mencatat batasan dataset (`PRSA_data_2010.1.1-2014.12.31.csv`: satu lokasi stasiun, periode 2010–2014, tanpa data emisi kendaraan/industri).

---

### Fase 2: Data Understanding *(Selesai)*
- [x] **2.1** Memeriksa dimensi dan kelengkapan waktu (`43.824` baris = 5 tahun penuh tanpa jam terlewat).
- [x] **2.2** Memetakan sebaran *missing values* pada `pm2.5` (`2.067` baris / `4,72%`, mayoritas tahun 2010–2012 dengan 20 *gap* panjang > 24 jam).
- [x] **2.3** Mengidentifikasi anomali fisik & sensor (`24` jam pertama kosong total, `1` baris `DEWP > TEMP`, `2` baris `pm2.5 == 0`, serta sifat akumulatif `Iws` per arah angin `cbwd`).
- [x] **2.4** Menganalisis distribusi (`skewness = 1,80`, lonjakan malam Imlek hingga `994` $\mu\text{g/m}^3$), pola musiman/harian, dan autokorelasi (`lag-1 = 0,965`, `lag-24 = 0,398`).

---

### Fase 3: Data Preparation — Pipeline Inti Bebas Leakage *(Selesai)*
- [x] **3.1 Pembersihan Data & Indeks Waktu**:
  - Menggabungkan `year, month, day, hour` menjadi `DatetimeIndex`.
  - Menghapus 24 jam pertama (`2010-01-01`) sehingga menyisakan `43.800` jam aktif.
  - Memperbaiki `DEWP > TEMP` (`1` baris) dan mengubah `pm2.5 == 0` (`2` baris) menjadi `NaN`.
  - Menyimpan masker `is_observed` (`41.755` jam asli) dan `gap_length`.
- [x] **3.2 Rekayasa Fitur (19 Fitur)**:
  - Dekomposisi kecepatan angin per jam (`wind_speed`) & `Iws_log = log1p(Iws)`.
  - Indikator kelembapan `temp_dewp_spread` (`TEMP - DEWP`) serta indikator biner `is_snow` dan `is_rain`.
  - Fitur waktu siklikal (`hour_sin`, `hour_cos`, `month_sin`, `month_cos`).
  - *One-Hot Encoding* arah angin (`cbwd_NE`, `cbwd_NW`, `cbwd_SE`, `cbwd_cv`).
- [x] **3.3 Pembagian Kronologis & Imputasi Kausal**:
  - **Train (`2010–2012`)**: `26.280` jam (`24.416` asli) $\rightarrow$ interpolasi linier khusus di dalam *Train*.
  - **Validation (`2013`)**: `8.760` jam (`8.678` asli) $\rightarrow$ *causal forward-fill* (`ffill`).
  - **Test (`2014`)**: `8.760` jam (`8.661` asli) $\rightarrow$ *causal forward-fill* (`ffill`).
- [x] **3.4 Normalisasi (`MinMaxScaler`)**:
  - `fit` hanya di *Train* (`feature_scaler`, `target_scaler`, dan `target_log_scaler`) + fungsi pembalik `inverse_pm25()` & `inverse_log_pm25()`.
- [x] **3.5 Pembentukan *Sliding Window* (`lookback = 24` jam)**:
  - Menyaring *window* *Train* yang targetnya bukan data asli atau melewati *gap* > 24 jam $\rightarrow$ **`23.967` sampel bersih**.
  - Menyiapkan `X_train_2d` `(23967, 456)`, `X_val_2d` `(8760, 456)`, dan `X_test_2d` `(8760, 456)` untuk keempat model `scikit-learn`.
  - Menghitung acuan awal **Naive Baseline ($y_{t-1}$)**: Val MAE = `13,21` $\mu\text{g/m}^3$, Test MAE = `11,96` $\mu\text{g/m}^3$, Test RMSE = `22,14` $\mu\text{g/m}^3$.

---

### Fase 3B: Persiapan Lingkungan & Adaptor Input Khusus `TimesFM v3.0` *(Berikutnya)*
> **Catatan Penting Arsitektur**: Keempat model `scikit-learn` menggunakan matriks *tabular sliding window* 24 jam (`X_*_2d` berukuran `456` kolom). Sebaliknya, **TimesFM v3.0** (`google/timesfm-3.0-pytorch`, 330M parameter) adalah *decoder-only time-series foundation model* yang memiliki normalisasi internal sendiri, bekerja secara *zero-shot* pada nilai skala asli ($\mu\text{g/m}^3$), mendukung *native covariates*, dan jauh lebih optimal bila diberi konteks riwayat panjang (mis. `512`–`2048` jam ke belakang, bukan sekadar 24 jam).

- [ ] **3B.1 Instalasi & Verifikasi Dependensi `TimesFM v3.0`**:
  - Memeriksa ketersediaan perangkat keras (CPU / GPU CUDA) dan menginstal `torch`, `huggingface_hub`, serta paket resmi `timesfm` / `timesfm3` dari repositori `google-research/timesfm`.
  - Memverifikasi akses unduh bobot model `google/timesfm-3.0-pytorch` dari Hugging Face (serta menyiapkan mekanisme *caching* prediksi ke file `.npy`/`.parquet` agar inferensi 8.760 jam tidak perlu diulang dari nol jika kernel di-*restart*).
- [ ] **3B.2 Penyelarasan Protokol Peramalan (*Fair Comparison Protocol*)**:
  - Menetapkan target ramalan yang **sama persis** untuk semua model pada setiap jam $t$ di tahun 2013 (*Validation*) dan 2014 (*Test*): memprediksi `pm2.5` pada jam $t$ hanya menggunakan informasi historis hingga jam $t-1$ (*past-only covariates*: cuaca & PM2.5 s.d. $t-1$) dan fitur kalender yang sudah pasti diketahui pada jam $t$ (*known future covariates*: `hour_sin`, `hour_cos`, `month_sin`, `month_cos` pada jam $t$).
  - Memastikan fitur cuaca aktual pada jam $t$ **tidak** bocor sebagai *known future covariate* ke TimesFM v3.0, agar adil dengan model `scikit-learn` yang hanya melihat cuaca s.d. $t-1$.
- [ ] **3B.3 Konstruksi *Rolling Batch Context* untuk `TimesFM v3.0`**:
  - Menyiapkan fungsi *rolling window* pada deret `pm2.5` skala asli (yang sudah memakai *causal `ffill`* di Val/Test) dengan panjang konteks `context_len` (mis. eksperimen di Validation antara `168` jam [1 minggu] vs `512` jam [~3 minggu]) dan `horizon_len = 1`.
  - Menyusun kovariat masa lalu (*past dynamic covariates*: `DEWP`, `TEMP`, `PRES`, `wind_speed`, `Iws_log`, `cbwd_*`, dll.) dan kovariat kalender masa depan (*past-future covariates*: fitur jam & bulan) sesuai tanda tangan API `TimesFM3Forecaster`.

---

### Fase 4: Modeling — Eksperimen 6 Model Pembanding

Seluruh pemilihan hiperparameter (*hyperparameter tuning*) dan keputusan transformasi target (`y_scaled` vs `y_log_scaled`) dilakukan **hanya berdasarkan skor Validation (2013)** pada `val_eval_mask` (`8.678` jam asli), tanpa melihat skor Test (2014).

- [ ] **4.0 Kerangka Kerja Pelatihan & Pencatatan Seragam**:
  - Membuat tabel penampung hasil eksperimen (`experiment_log`) dan fungsi pembantu `evaluate_predictions(y_true_raw, y_pred_raw, mask)` yang otomatis menghitung metrik pada satuan asli $\mu\text{g/m}^3$, memangkas prediksi negatif (`np.clip(pred, 0, None)`), dan mencatat waktu pelatihan (*training time*) serta waktu inferensi (*inference latency*).
  - Opsional tambahan fitur ringkasan statistik *window* 24 jam (mis. rata-rata, simpangan baku, selisih `t-1 - t-2`, `t-1 - t-24`) untuk dicoba di Validation pada model linear/pohon bila meningkatkan performa di atas *raw flattened* `456` kolom.

- [ ] **4.1 Model 0 — Acuan Dasar (*Naive Persistence Baseline*)**:
  - Merumuskan $\hat{y}_t = y_{t-1}$ sebagai batas bawah performa yang wajib dikalahkan oleh seluruh model ML dan Foundation Model.

- [ ] **4.2 Model 1 — `Ridge Regression` (`sklearn.linear_model.Ridge`)**:
  - Melatih model regresi linier berpenalti $L_2$ di atas `X_train_2d` (sangat cocok mengatasi multikolinearitas tinggi antara `TEMP`, `DEWP`, `PRES`, dan *lag* berurutan `t-1..t-24`).
  - Melakukan pencarian nilai regularisasi `alpha` terbaik (mis. `[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]`) dan membandingkan target langsung (`y_train`) vs target logaritmik (`y_train_log`) pada *Validation (2013)*.

- [ ] **4.3 Model 2 — `Decision Tree Regressor` (`sklearn.tree.DecisionTreeRegressor`)**:
  - Melatih pohon keputusan tunggal non-linear sebagai pembanding terhadap model *ensemble*.
  - Mengendalikan *overfitting* parah khas pohon tunggal pada data deret waktu dengan men-*tuning* `max_depth` (mis. `[5, 8, 12, 16]`), `min_samples_leaf` (mis. `[10, 25, 50, 100]`), dan fungsi *loss* `criterion` (`squared_error` vs `friedman_mse` / `absolute_error` bila waktu komputasi memadai) pada *Validation (2013)*.

- [ ] **4.4 Model 3 — `Random Forest Regressor` (`sklearn.ensemble.RandomForestRegressor`)**:
  - Melatih *bagging ensemble* pohon keputusan menggunakan paralelisasi `n_jobs=-1` dan `random_state=42`.
  - Men-*tuning* kombinasi `n_estimators` (mis. `200`–`300`), `max_depth` (mis. `[12, 18, 24, None]`), `min_samples_leaf` (mis. `[5, 10, 20]`), dan `max_features` (mis. `'sqrt'`, `0.3`, `0.5`) pada *Validation (2013)*.
  - Mengekstrak *feature importance* untuk melihat *lag* jam ke berapa dan variabel cuaca mana yang paling menentukan prediksi.

- [ ] **4.5 Model 4 — `HistGradientBoostingRegressor` (`sklearn.ensemble.HistGradientBoostingRegressor`)**:
  - Melatih model *histogram-based gradient boosting* (setara kecepatan dan mekanisme *binning* LightGBM di `scikit-learn`) dengan *early stopping* berbasis data *Validation (2013)*.
  - Men-*tuning* fungsi *loss* (`squared_error` vs `absolute_error` vs `poisson` untuk distribusi miring ke kanan), `learning_rate` (mis. `[0.03, 0.05, 0.1]`), `max_iter` (mis. `500`–`1000`), `max_leaf_nodes` (`[31, 63, 127]`), `min_samples_leaf` (`[20, 50]`), dan `l2_regularization` pada *Validation (2013)*.

- [ ] **4.6 Model 5 — `TimesFM v3.0` (`google/timesfm-3.0-pytorch` — Google Research)**:
  - Menjalankan inferensi *zero-shot* pada *Validation (2013)* untuk membandingkan dua konfigurasi kemampuan TimesFM v3.0:
    1. **TimesFM v3.0 (Univariate Zero-Shot)**: Hanya menggunakan deret historis `pm2.5` (menguji kekuatan murni *pre-trained foundation model* pada pola autokorelasi & musiman).
    2. **TimesFM v3.0 (With Native Covariates)**: Menyertakan kovariat historis cuaca/angin + kovariat kalender siklikal.
  - Memilih konfigurasi panjang konteks (`context_len`) terbaik di *Validation (2013)*, lalu menjalankan *batched inference* penuh untuk `8.760` jam pada **Test (2014)** dan menyimpan prediksi titik (*point forecast*) beserta kuantil ketidakpastiannya (*probabilistic quantiles*, mis. P10–P90).

- [ ] **4.7 Pembekuan Model & Inferensi Final pada Test Set (2014)**:
  - Mengambil konfigurasi hiperparameter terbaik masing-masing model dari *Validation (2013)*.
  - Menghasilkan vektor ramalan penuh `8.760` jam tahun 2014 dalam satuan asli $\mu\text{g/m}^3$ untuk seluruh model (`Naive`, `Ridge`, `DecisionTree`, `RandomForest`, `HistGradientBoosting`, dan `TimesFM v3.0`).

---

### Fase 5: Evaluation — Pengujian Akurasi & Analisis Mendalam di Test (2014)

Seluruh metrik evaluasi pada Test (2014) **wajib disaring dengan `test_eval_mask` (`8.661` jam observasi sensor asli)** agar 99 jam yang aslinya kosong tidak mengotori penilaian.

- [ ] **5.1 Papan Peringkat (*Leaderboard*) Metrik Regresi Kuantitatif**:
  - Menyusun tabel perbandingan lengkap di Validation (2013) dan Test (2014) menggunakan:
    - **MAE** ($\mu\text{g/m}^3$) — rata-rata selisih mutlak.
    - **RMSE** ($\mu\text{g/m}^3$) — kepekaan terhadap kesalahan besar saat lonjakan polusi ekstrem.
    - **MedAE** (*Median Absolute Error*) — error tipikal jam-ke-jam yang tahan pencilan.
    - **$R^2$ Score** — proporsi variansi PM2.5 yang berhasil dijelaskan.
    - **sMAPE (%)** — persentase error simetris (aman saat nilai aktual PM2.5 sangat kecil mendekati `2` $\mu\text{g/m}^3$).
    - **Skill Score terhadap Naive Baseline (%)**: $\left(1 - \frac{\text{MAE}_{\text{model}}}{\text{MAE}_{\text{naive}}}\right) \times 100\%$.
    - **Waktu Latih & Waktu Inferensi**.

- [ ] **5.2 Evaluasi Konteks Bisnis: Akurasi Peringatan Dini Kualitas Udara (Kategori EPA)**:
  - Memetakan nilai aktual dan hasil ramalan tiap model ke **6 Kategori EPA** (Baik, Sedang, Tidak Sehat bagi Kelompok Sensitif, Tidak Sehat, Sangat Tidak Sehat, Berbahaya) sesuai Bab 2.4, serta **Alarm Biner Peringatan Dini** (`PM2.5 > 150` $\mu\text{g/m}^3$ / Tidak Sehat ke atas).
  - Menghitung **Overall Classification Accuracy (%)**, **Balanced Accuracy**, serta **Precision, Recall (tingkat keberhasilan mendeteksi bahaya), dan F1-Score** untuk masing-masing dari ke-6 model + *Confusion Matrix*.

- [ ] **5.3 Analisis Diagnostik Kondisional & Uji *Lagging Effect***:
  - Membedah performa model pada kondisi kritis:
    - **Per Musim** (Musim Dingin puncak polusi vs Musim Panas).
    - **Per Arah & Kecepatan Angin** (saat angin tenang `cv` / `SE` yang mengakumulasi polutan vs saat angin kencang `NW` yang menyapu polutan secara mendadak — momen di mana *Naive Baseline* biasanya gagal parah).
    - **Khusus Episode Ekstrem** (`PM2.5 aktual > 300` $\mu\text{g/m}^3$ / kategori Berbahaya).
  - Memeriksa korelasi silang (*cross-correlation*) residual untuk memastikan model benar-benar mengantisipasi perubahan cuaca, bukan sekadar "mengekor" 1 jam di belakang kurva asli.

- [ ] **5.4 Visualisasi Komparatif untuk Laporan**:
  - Grafik batang perbandingan MAE & RMSE seluruh model terhadap *Naive Baseline*.
  - Plot deret waktu *Actual vs Predicted* (zoom-in 7–14 hari pada episode kabut asap ekstrem musim dingin 2014 + pita interval kepercayaan kuantil dari `TimesFM v3.0`).
  - *Scatter plot* Nilai Aktual vs Prediksi & distribusi *error* (residual boxplot) antarmodel.
  - Grafik *Feature Importance* / koefisien utama dari model pohon & Ridge untuk menjawab pertanyaan bisnis ("faktor cuaca dan lag mana yang paling dominan?").

- [ ] **5.5 Uji Signifikansi Statistik & Penentuan Model Pemenang**:
  - Menjalankan uji statistik berpasangan pada error absolut/kuadrat di Test set (mis. *Diebold-Mariano test* atau *Wilcoxon signed-rank test*) antara model peringkat 1 dan peringkat 2.
  - Menilai *trade-off* antara **akurasi prediksi**, **kemampuan menangkap puncak bahaya (*recall* polusi tinggi)**, **kebutuhan komputasi (*zero-shot* 330M parameter vs model ringan CPU)**, dan **kemudahan interpretasi** sesuai tujuan bisnis Bab 1.

---

### Fase 6: Deployment & Penutup CRISP-DM

- [ ] **6.1 Penyimpanan Artefak Pipeline**:
  - Menyimpan *scaler* (`feature_scaler`, `target_scaler`), daftar fitur (`feature_cols`), hasil prediksi Test (`.csv`/`.parquet`), serta model terbaik ke dalam folder `artifacts/` atau `models/`.
- [ ] **6.2 Prototipe Fungsi Peringatan Dini Operasional**:
  - Membuat fungsi siap pakai `predict_beijing_pm25_early_warning(recent_history_df)` di notebook yang menerima data observasi jam-jam terakhir, menjalankan pipeline *Data Preparation* secara otomatis, mengeluarkan angka prediksi PM2.5 ($\mu\text{g/m}^3$), kategori EPA, dan rekomendasi peringatan masyarakat.
- [ ] **6.3 Dokumentasi Kesimpulan Akhir CRISP-DM**:
  - Menulis ringkasan temuan utama perbandingan *Foundation Model* (`TimesFM v3.0`) vs *Classical ML* (`Ridge`, `Decision Tree`, `Random Forest`, `HistGradientBoosting`), keterbatasan operasional, serta rekomendasi pengembangan selanjutnya (mis. peramalan multi-jam `6–24 jam` ke depan dan penambahan data multi-stasiun).
