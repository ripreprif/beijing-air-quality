# Rangkuman Lengkap Tahapan & Hasil Akhir Proyek (CRISP-DM × MLOps)

Dokumen ini menjelaskan seluruh perjalanan pengerjaan proyek peramalan **PM2.5 Beijing (`2010–2014`)** dari persiapan data, penataan standar industri MLOps, hingga hasil pertandingan akhir ke-6 model pada data ujian **Test (2014)** dengan bahasa yang mudah dipahami beserta angka-angka lengkapnya.

---

## Gambaran Besar Proyek

Kita membangun sistem untuk **meramal kadar polusi udara PM2.5 satu jam ke depan** di Beijing dan menguji keakuratannya secara jujur pada **data ujian tahun 2014 (`8.661` jam pengukuran sensor asli)** dengan membandingkan **6 model**:
1. **Naive Persistence Baseline** — tebakan sederhana *"polusi jam ini sama dengan 1 jam lalu"* (tolok ukur minimal yang wajib dikalahkan).
2. **Ridge Regression** — regresi garis lurus berpenalti (cepat & stabil).
3. **Decision Tree** — satu pohon keputusan tunggal.
4. **Random Forest** — ratusan pohon keputusan yang melakukan *voting* bersama.
5. **HistGradientBoosting** — pohon keputusan bertingkat modern yang saling mengoreksi kesalahan pohon sebelumnya.
6. **TimesFM v3.0 (`google/timesfm-3.0-pytorch`)** — *Foundation Model* deret waktu buatan **Google Research** berukuran **330 juta parameter** yang langsung meramal secara *zero-shot* (tanpa pernah dilatih ulang pada data Beijing!).

*(Ditambah 1 model kontrol `DummyMean` yang hanya menebak angka rata-rata untuk membuktikan bahwa semua model benar-benar belajar).*

---

## 1. Tahap Data Preparation (Membersihkan Data & Mencegah Kebocoran Masa Depan)

Pada kode awal, seluruh data 2010–2014 sempat diisi nilai kosongnya dan diubah skalanya bersamaan sebelum dibagi menjadi *Train* dan *Test*. Itu diperbaiki total agar **100% jujur mengikuti alur waktu (*zero data leakage*)**:

1. **Membersihkan Cacat Sensor**:
   - Data mentah berjumlah **43.824 jam** (`2010–2014`).
   - **24 jam pertama (`1 Januari 2010`) dihapus** karena sensor mati total (`100% NaN`), menyisakan **43.800 jam aktif**.
   - **1 baris** salah catat fisik (`DEWP 13°C > TEMP 12°C` pada `8 Okt 2010`) dikoreksi, dan **2 baris** `PM2.5 = 0` (`28 Sep 2012`) diubah menjadi `NaN`.
   - Dari `43.800` jam aktif, tercatat **41.755 jam (95,33%)** adalah observasi sensor asli (`is_observed = True`), dan **2.045 jam (4,67%)** kosong.
2. **Memperkaya Fitur dari 8 Kolom Menjadi 19 Fitur per Jam**:
   - Memecah kecepatan angin kumulatif `Iws` menjadi **kecepatan angin per jam sesungguhnya (`wind_speed`)** + `log1p(Iws)`.
   - Menambahkan indikator kelembapan **`temp_dewp_spread` (`TEMP - DEWP`)**, penanda hujan (`is_rain`) & salju (`is_snow`).
   - Menambahkan gelombang waktu siklikal (**`hour_sin, hour_cos, month_sin, month_cos`**) serta **One-Hot Encoding** arah angin (`cbwd_NE, cbwd_NW, cbwd_SE, cbwd_cv`).
3. **Pembagian Kronologis 3 Periode & Imputasi Jujur**:
   - **Train (`2010–2012`)**: **26.280 jam** (`24.416` asli) $\rightarrow$ diisi interpolasi khusus di dalam Train, lalu disaring hanya jendela bersih tanpa sensor mati > 24 jam $\rightarrow$ menghasilkan **`23.967` sampel latihan bersih × `456` kolom** (`24 jam × 19 fitur`).
   - **Validation (`2013`)**: **8.760 jam** (`8.678` asli) $\rightarrow$ jam kosong hanya diisi angka jam terakhir sebelumnya (*causal forward-fill*) untuk input fitur, dan penilaian dilakukan murni pada `8.678` jam asli.
   - **Test (`2014`)**: **8.760 jam** (`8.661` asli) $\rightarrow$ *causal forward-fill*, penilaian akhir dilakukan murni pada **`8.661` jam sensor asli**.

---

## 2. Standarisasi MLOps (`mlops-prototyping` & `mlops-initialization`)

1. **Struktur 7 Bagian Baku di `beijingpm25new.ipynb`**:
   - Ditata menjadi alur standar industri: `1. Title & Purpose` $\rightarrow$ `2. Imports` $\rightarrow$ `3. Configs` $\rightarrow$ `4. Datasets` $\rightarrow$ `5. Analysis / EDA` $\rightarrow$ `6. Modeling` $\rightarrow$ `7. Evaluations`.
   - Memakai `ColumnTransformer` dan `sklearn.pipeline.Pipeline` resmi sehingga `MinMaxScaler` dijamin hanya belajar dari data *Train*.
2. **Lingkungan Proyek Modern (`uv` + Python `3.14.5` + MLflow SQLite)**:
   - Dibangun `.venv` terisolasi berbasis **Python `3.14.5`** dengan pengunci versi `uv.lock`, `.gitignore`, `pyproject.toml`, `mise.toml`, `.vscode/settings.json`, `README.md`, `AGENTS.md`, serta `src/` & `tests/` tanpa merusak riwayat *commit* Git lama Anda.
   - Dipasang **`torch 2.15.0+cpu`** ringan, paket resmi **`timesfm 3.0.2`**, bobot **`google/timesfm-3.0-pytorch` (`1,32 GB`)**, dan database pelacak eksperimen **`sqlite:///mlflow.db`**.

---

## 3. Tahap Modeling (Penyetelan Model di Data Validation 2013)

Seluruh penyetelan (*tuning*) dilakukan **hanya melihat nilai Validation (2013)** tanpa menyentuh data Test (2014):
- **`Ridge`**: Setelan terbaik `alpha = 0.1` pada target langsung (`Val MAE = 13,333 µg/m3`, `Val RMSE = 23,600 µg/m3`).
- **`DecisionTree`**: Pohon dibatasi dangkal (`max_depth = 6, min_samples_leaf = 50`) agar tidak menghafal noise (`Val MAE = 13,886 µg/m3`).
- **`RandomForest`**: Setelan `200 pohon, max_depth = 20, min_samples_leaf = 5, max_features = 0.5` berhasil menembus di bawah Naive Baseline (`Val MAE = 12,935 µg/m3`).
- **`HistGradientBoosting`**: Mengubah fungsi tujuan ke **`loss = "absolute_error"`** membuat model sangat tahan terhadap lonjakan ekstrem polusi/petasan di Beijing (`Val MAE = 12,777 µg/m3`).
- **`TimesFM v3.0 (Zero-Shot)`**: Memakai konteks riwayat panjang **`512` jam (~3 minggu ke belakang)** langsung meraih nilai terbaik di Validation (`Val MAE = 12,615 µg/m3`) tanpa latihan sepeser pun!

---

## 4. Hasil Akhir Evaluasi pada Data Ujian Test (2014) — `8.661` Jam Asli

### A. Papan Peringkat Utama (*Final Leaderboard Test 2014*)

> **Cara membaca tabel**: Untuk **MAE, RMSE, MedAE, dan sMAPE**, angka **semakin kecil semakin akurat**. Untuk **$R^2$ dan Skill vs Naive**, angka **semakin besar semakin bagus**.

| Peringkat | Model | MAE (µg/m³) | RMSE (µg/m³) | MedAE (µg/m³) | $R^2$ Score | sMAPE (%) | Peningkatan vs Naive | Waktu Latih | Waktu Ramal 1 Tahun |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **🥇 1** | **HistGradientBoosting** | **11,315** | 20,938 | **6,169** | 0,9499 | **16,34%** | **+5,39%** | 11,47 dtk | **0,11 dtk** |
| **🥈 2** | **TimesFM v3.0 (Zero-Shot)** | **11,356** | 20,981 | 6,408 | 0,9497 | 17,12% | **+5,04%** | **0,00 dtk** | 664,20 dtk (CPU) |
| **🥉 3** | **RandomForest** | **11,533** | **20,797** | 6,595 | **0,9506** | 17,42% | **+3,56%** | 49,23 dtk | 0,16 dtk |
| 4 | **Naive Persistence ($y_{t-1}$)** | 11,959 | 22,136 | 7,000 | 0,9440 | 17,40% | 0,00% *(Acuan)* | 0,00 dtk | 0,001 dtk |
| 5 | **Ridge Regression** | 12,141 | 21,356 | 7,616 | 0,9479 | 22,84% | -1,52% *(unggul RMSE)* | **0,30 dtk** | **0,06 dtk** |
| 6 | **DecisionTree** | 12,477 | 22,375 | 6,998 | 0,9428 | 18,22% | -4,33% | 1,74 dtk | 0,07 dtk |
| 7 | *DummyMean (Kontrol)* | *68,809* | *93,526* | *58,497* | *0,0000* | *75,35%* | *-475,38%* | *1,43 dtk* | *0,06 dtk* |

### B. Ketepatan Peringatan Dini Kualitas Udara EPA (Tujuan Bisnis Utama)

Ketika angka ramalan diterjemahkan menjadi **6 Kategori Kualitas Udara EPA** (Baik s.d. Berbahaya) serta **Alarm Peringatan Dini Masyarakat (`PM2.5 > 150 µg/m³` / Tidak Sehat)**:

| Model | Akurasi 6-Kategori EPA | Akurasi Alarm Bahaya (`> 150`) | Recall Bahaya (Berhasil Mendeteksi Bahaya) | Skor F1 Alarm Bahaya |
| :--- | :---: | :---: | :---: | :---: |
| **TimesFM v3.0 (Zero-Shot)** | 80,28% | **96,44%** | **91,25%** | **91,14%** |
| **RandomForest** | 79,77% | 96,27% | 91,19% | 90,75% |
| **HistGradientBoosting** | **80,73%** | 96,21% | 90,90% | 90,59% |
| **Ridge Regression** | 78,22% | 96,13% | 90,79% | 90,40% |
| **Naive Persistence** | 79,94% | 96,10% | 90,27% | 90,27% |
| **DecisionTree** | 79,83% | 96,07% | 87,10% | 89,90% |

---

## 5. Temuan Penting & Kesimpulan yang Mudah Dipahami

1. **Mengapa `HistGradientBoosting` (dan `RandomForest`) Lebih Bagus di Data Train & Rata-Rata Tahunan, tetapi Saat Dicoba pada Rentang Hari Tertentu di Test Justru Lebih Bagus `TimesFM v3.0`?**
   - **Perbedaan Cara Belajar (*Belajar Langsung di Train vs Zero-Shot*)**: `HistGradientBoosting` (`Train MAE = 11,256 µg/m³`) dan `RandomForest` (`Train MAE = 7,114 µg/m³`) memang dilatih menyesuaikan diri dengan `23.967` sampel **Train (`2010–2012`)**. Sebaliknya, **`TimesFM v3.0`** adalah model *Zero-Shot* (`0` detik latihan di data Beijing) sehingga tidak memiliki skor hafalan di Train.
   - **Efek "Atap Daun Pohon" (*Leaf Ceiling*) vs Normalisasi Dinamis `TimesFM v3.0`**: Model pohon memprediksi nilai berdasarkan rata-rata/median kotak daun (`min_samples_leaf = 20`). Akibatnya, saat terjadi **kabut asap ekstrem (`PM2.5 > 250–570 µg/m³`, seperti pada 19–28 Februari 2014 atau 7–12 Oktober 2014)**, garis tebakan `HistGradientBoosting` tertahan rata di puncak (~`490 µg/m³`). Sebaliknya, `TimesFM v3.0` menyesuaikan skalanya secara dinamis dari riwayat `512` jam terakhir sehingga sanggup mendaki puncak ekstrem hingga `> 550 µg/m³` (`MAE Episode Feb = 15,70` vs `HGBoost = 17,19 µg/m³`; `MAE pada PM2.5 > 250 = 23,63` vs `HGBoost = 25,33 µg/m³`).
   - **Dominasi Hari Normal di Rata-Rata Setahun Penuh**: Karena **`64,1%` jam di tahun 2014 (`5.549` dari `8.661` jam)** adalah polusi rendah–sedang (`<= 100 µg/m³`)—di mana `HistGradientBoosting` menang tajam (`MAE = 7,90` vs `TimesFM = 8,24 µg/m³`)—maka jika dirata-ratakan setahun penuh `HistGradientBoosting` unggul tipis (`11,315` vs `11,356 µg/m³`), sedangkan jika diuji pada minggu-minggu polusi tinggi `TimesFM v3.0` tampil lebih unggul!
2. **Pemisahan Visualisasi Keakuratan vs Visualisasi Ramalan di Notebook**:
   - **Visualisasi Keakuratan (`Bagian 7.4` / `fig1`)**: Grafik batang MAE & RMSE yang otomatis men-*highlight* batang error terkecil (`★ TERKECIL`).
   - **Visualisasi Ramalan Terpisah per Model (`Bagian 7.5` / `fig2`)**: 6 panel terpisah (`1 panel = 1 model`) supaya garis antarmodel tidak saling bertabrakan.
   - **Visualisasi Kedekatan Tebakan Terbaik vs Aktual (`Bagian 7.6` / `fig4`)**: Menampilkan siklus 72 jam (`2–4 November 2014`, `2` s.d. `255 µg/m³`) di mana `HistGradientBoosting` (`MAE = 5,62`, `MedAE = 3,34 µg/m³`) dan `TimesFM v3.0` (`MAE = 5,86`, `MedAE = 3,39 µg/m³`) menempel sangat rapat dengan angka sensor asli (45–46 dari 72 jam hanya berselisih `<= 5 µg/m³`, bahkan sampai `0,04–0,33 µg/m³`!).
3. **Duel Sengit Juara 1 & 2 (`HistGradientBoosting` vs `TimesFM v3.0`)**:
   - **`HistGradientBoosting`** keluar sebagai juara #1 tipis secara keseluruhan dengan rata-rata meleset (**MAE**) paling kecil (**`11,315 µg/m³`**, median meleset hanya **`6,17 µg/m³`**), akurasi 6-kategori EPA tertinggi (**`80,73%`**), serta super cepat di CPU (latihan **11,5 detik**, meramal 1 tahun penuh hanya **0,11 detik**!). Uji statistik *Wilcoxon* membuktikan keunggulannya atas Naive Baseline sangat nyata (`p = 1,07 × 10⁻²⁸`).
   - **`TimesFM v3.0` dari Google Research** membuktikan kehebatan *Foundation Model* modern: **meskipun belum pernah melihat data Beijing saat dilatih (*0 detik training / zero-shot*)**, ia langsung meraih peringkat #2 sangat ketat (**`MAE = 11,356 µg/m³`**—hanya terpaut `0,04 µg/m³` dari juara 1!), mengalahkan `RandomForest`, `Ridge`, `DecisionTree`, dan `Naive Baseline`.
   - Lebih hebat lagi, **`TimesFM v3.0` menjadi juara #1 dalam mendeteksi Alarm Peringatan Dini Bahaya `> 150 µg/m³`** (`Akurasi 96,44%`, `F1 = 91,14%`) sekaligus menyediakan **pita ketidakpastian P10–P90** yang terkalibrasi nyaris sempurna (**`79,33%`** nilai asli tahun 2014 jatuh tepat di dalam rentang prediksi 80% miliknya!).
4. **Kapan Model Machine Learning Jauh Mengalahkan Tebakan Sederhana (*Naive*)?**
   - Pada **707 jam perubahan cuaca mendadak** (ketika polusi melonjak atau disapu bersih angin > `30 µg/m³` dalam sejam), *Naive Baseline* kewalahan (`MAE = 56,18 µg/m³`), sedangkan **`RandomForest` (`49,35`)**, **`Ridge` (`49,40`)**, **`HistGradientBoosting` (`49,75`)**, dan **`TimesFM v3.0` (`50,57`)** berhasil memangkas kesalahan hingga **`6–7 µg/m³`** lebih akurat!
   - Saat bertiup angin bersih dari Barat Laut (**`NW`**) dan Timur Laut (**`NE`**), `HistGradientBoosting` menekan error hingga **`10,29–10,31 µg/m³`** berkat fitur kecepatan angin per jam (`wind_speed`) dan titik embun (`DEWP`) yang kita rekayasa di Tahap 3.
5. **Kenapa `Decision Tree` Tunggal Kalah, tapi `Random Forest` & `HistGradientBoosting` Menang?**
   - Satu pohon tunggal (`DecisionTree`, `MAE = 12,477`) memotong angka secara kaku per kotak tangga sehingga kalah dari *Naive Baseline*. Sebaliknya, ketika ratusan pohon digabungkan (`RandomForest`, peraih **RMSE terbaik `20,797 µg/m³`** dan **$R^2$ tertinggi `0,9506`**) atau disusun saling mengoreksi (`HistGradientBoosting`), prediksinya menjadi jauh lebih halus dan akurat.
6. **Rekomendasi Operasional (Deployment)**:
   - Seluruh grafik laporan (`fig1`..`fig3`), tabel prediksi lengkap (`test_2014_all_predictions.parquet`), papan peringkat (`final_leaderboard_2014.csv`), dan bundel model siap pakai (`best_sklearn_early_warning_bundle.joblib`) telah tersimpan otomatis di folder `artifacts/`.
   - Pada uji simulasi malam kabut asap berbahaya (`25 Februari 2014 00:00`, nilai sensor asli **`371,0 µg/m³`**), fungsi operasional `predict_beijing_pm25_early_warning()` meramal **`373,27 µg/m³` (meleset hanya `2,27 µg/m³`!)** dan otomatis menyalakan status **`6. Berbahaya (issue_public_warning = True)`**.
