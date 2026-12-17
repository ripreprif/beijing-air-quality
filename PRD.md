# PRD.md — Product Requirements Document
## Redesign Web Prediksi Kualitas Udara PM2.5 Beijing (Folio Editorial UI × FastAPI)

- **Nama Produk**: Prakiraan & Cerita Data PM2.5 Beijing (*Beijing PM2.5 Air Quality Story & Forecast*)
- **Bahasa Antarmuka**: Bahasa Indonesia (gaya penceritaan populer / ramah orang awam, bebas jargon berat)
- **Arsitektur Target**: Vite + TypeScript + Vanilla SVG/CSS (**Folio Design System**) di atas backend **FastAPI** (`src/beijing_pm25/api/`)
- **Status Aplikasi Lama**: Antarmuka Streamlit (`streamlit_app.py` & `src/beijing_pm25/web/`) dan notebook eksperimen (`beijingpm25new.ipynb`) **tetap dipertahankan utuh 100%** sebagai arsip & cadangan.

---

## 1. Visi Produk & Tujuan Utama

Proyek machine learning ini memiliki fondasi teknis yang sangat kuat (**CRISP-DM × MLOps**, *Zero Data Leakage*, evaluasi `is_observed == True`, 456 fitur lag fisika atmosfer, multi-horizon `1 Jam` & `6 Jam`, serta komparasi 7 arsitektur hingga *Foundation Model* **`TimesFM v3.0`** 330 juta parameter). Namun, antarmuka Streamlit saat ini terbatasi oleh *server rerun* di setiap klik, bundel JS berat, serta keterbatasan tata letak untuk penceritaan visual (*scrollytelling*).

Redesign ini bertujuan mengubah proyek tersebut menjadi **aplikasi web editorial yang sangat ringan, instan (60fps), dan mudah dipahami oleh pembaca awam**, mengadopsi sistem desain **Folio** (*Swiss/Editorial Data Journalism*):
1. **Ramah Orang Awam (*Layperson-First Storytelling*)**: Menjelaskan *mengapa partikel PM2.5 berbahaya bagi paru-paru*, *bagaimana sistem peringatan dini bekerja tanpa "mencontek masa depan"*, dan *mengapa model AI yang berbeda unggul pada situasi cuaca yang berbeda* menggunakan bahasa sehari-hari dan analogi sederhana—sambil tetap menyediakan angka presisi di balik laci *"Lihat tabel data"* dan *Glosarium*.
2. **Sangat Ringan & Cepat (*Ultra-Light & Fast*)**: Tanpa pustaka grafik pihak ketiga yang berat (0 MB Plotly/React runtime). Bundel frontend terkompilasi ditargetkan **`< 250 KB`**, pergantian 7 tema warna berjalan **`0 ms`** lewat variabel CSS, dan respons JSON FastAPI berjalan **`< 15 ms`** dari memori ter-cache.
3. **Hemat Memori (*Lazy-Loaded Models*)**: Model `.joblib` hanya dimuat ke RAM saat pengguna benar-benar menekan prediksi di halaman *Uji Coba Ramal*, dan `TimesFM v3.0` secara default menggunakan cache Parquet + aproksimasi Delta cepat (`0 MB` beban PyTorch) sehingga aman di-hosting pada server gratis.

---

## 2. Audiens & Prinsip Penulisan Bahasa Indonesia

### Target Pembaca
1. **Pembaca Awam / Non-Teknis (Prioritas Utama)**: Mahasiswa lintas jurusan, penguji, rekruter, atau masyarakat umum yang ingin mengerti *apa yang dikerjakan proyek ini dan apa manfaat nyatanya* dalam waktu 2–3 menit.
2. **Pembaca Teknis / Penguji ML (Prioritas Kedua)**: Dosen atau praktisi data yang ingin memverifikasi kejujuran metodologi (*Zero Data Leakage*), skor `MAE / RMSE / R² / Skill / PICP P10–P90`, studi ablasi kovariat, dan uji coba skenario cuaca ekstrem.

### Aturan Gaya Bahasa & Anti-Bloat (Wajib Dipatuhi)
- **Gunakan Bahasa Indonesia yang jernih dan konkret**: Jelaskan istilah teknis lewat padanan sederhana saat pertama kali muncul (mis. *"MAE (rata-rata melesetnya tebakan dalam µg/m³)"*, *"Zero Data Leakage (aturan larangan mengintip data masa depan)"*, *"DEWP / Titik Embun (ukuran seberapa lembap dan lengket udara)"*).
- **Pengungkapan Bertahap (*Progressive Disclosure*)**: Tampilkan **1 kalimat kesimpulan utama** di permukaan, lalu simpan rincian hiperparameter, rumus, dan tabel angka mentah di dalam tombol lipat `Lihat tabel data` atau panel `Glosarium`.
- **Bebas *AI Marketing Slop* & Bebas Emoji Dekoratif**: Dilarang memakai kalimat promosi generik (*"Selamat datang di platform berbasis AI canggih..."*) atau menempelkan emoji dekoratif pada judul, kartu KPI, dan tombol.
- **Bebas *Card Bloat***: Jangan membungkus paragraf cerita biasa di dalam kotak-kotak kartu berbingkai. Ikuti estetika majalah cetak **Folio**: tipografi tajam di atas bidang kertas (`--paper`) yang dipisahkan oleh garis tipis tegas (`1px solid var(--ink)` / `var(--rule)`).

---

## 3. Struktur Direktori Proyek (Target Folder Structure)

Penambahan dilakukan secara modular di dalam repositori yang sama tanpa merusak tata letak `src/` MLOps maupun `streamlit_app.py`:

```text
time-series/
├── configs/
│   └── config.yaml                      # Konfigurasi tunggal proyek (path, split, EPA, hiperparameter)
├── artifacts/                           # Artefak terlatih (.joblib, .parquet, .csv) — diabaikan git
│   ├── models/                          # Pipeline H=1 per model untuk lazy-loading
│   └── h6/                              # Pipeline & laporan multi-horizon H=6 (t..t+5)
│
├── frontend/                            # [BARU] Aplikasi Web Editorial Folio (Vite + TypeScript + SVG)
│   ├── index.html                       # Shell HTML semantik, font Geist & Geist Mono, early theme boot
│   ├── package.json                     # Zero runtime dependency berat (hanya devDependency Vite & TS)
│   ├── tsconfig.json                    # Konfigurasi TypeScript ketat (strict: true)
│   ├── vite.config.ts                   # Konfigurasi build ke frontend/dist + proxy /api ke FastAPI :8000
│   └── src/
│       ├── main.ts                      # Bootstrapping aplikasi, router 3-halaman, shortcut keyboard
│       ├── types.ts                     # Kontrak tipe TypeScript selaras skema Pydantic FastAPI
│       ├── api.ts                       # Klien fetch HTTP ringan + in-memory cache per sesi browser
│       ├── styles/
│       │   ├── tokens.css               # 7 tema warna WCAG 2.2 AA, skala tipografi fluid, grid 8pt
│       │   ├── layout.css               # Top folio band, 12-col spined spread, drawer dialog, colophon
│       │   └── components.css           # Tabel data, kontrol segmen, tooltip, scrollytelling, playground
│       ├── components/
│       │   ├── header-band.ts           # Pita navigasi atas: 3 menu utama + indikator seksi + tombol panel
│       │   ├── control-panel.ts         # Drawer <dialog>: 7 tema warna, monitor RAM model, & Glosarium cepat
│       │   ├── tooltip.ts               # Pengendali tooltip mengambang ramah keyboard & pointer
│       │   ├── figure-caption.ts        # Caption "GAMBAR 0X" + toggle aksesibilitas "Lihat tabel data"
│       │   └── epa-badge.ts             # Komponen status kesehatan 6-level US EPA & rekomendasi aksi
│       ├── charts/
│       │   ├── unit-matrix.ts           # Matriks 365 hari uji 2014 (animasi translate3d per EPA/musim/alarm)
│       │   ├── stacked-bar.ts           # Bar proporsi 100% pembagian waktu kronologis & kelengkapan sensor
│       │   ├── dumbbell.ts              # Grafik Dumbbell animasi (pergeseran error 1 Jam vs 6 Jam / Kovariat)
│       │   ├── rotated-kpi-bars.ts      # Bar vertikal khas Folio dengan angka berputar per rezim cuaca
│       │   ├── scrolly-models.ts        # Visualisasi lengket (sticky) cara kerja 7 model saat cerita digulir
│       │   ├── heatmap.ts               # Matriks korelasi cuaca & matriks Model×Horizon dengan crosshair
│       │   ├── waffle-diverging.ts      # Kotak 10×10 proporsi EPA / cakupan P10–P90 + bar bias model
│       │   ├── scatter-ols.ts           # Plot sebar Aktual vs Prediksi dengan garis tren OLS & R² instan
│       │   ├── timeseries-canvas.ts     # Grafik kurva per jam 2014 cepat (zoom/pan + pita P10–P90 TimesFM)
│       │   └── sparkline-table.ts       # Tabel papan peringkat interaktif (cari, urut, bar inline, ekspor CSV)
│       └── views/
│           ├── home-view.ts             # Halaman 1: Beranda (Storytelling & Penjelasan Proyek Awam)
│           ├── data-report-view.ts      # Halaman 2: Data & Laporan (Long-Scroll Editorial Report 01..08)
│           └── playground-view.ts       # Halaman 3: Uji Coba Ramal (Dedicated Interactive Forecast Spread)
│
├── src/beijing_pm25/
│   ├── config.py                        # Skema Pydantic AppConfig & loader OmegaConf (Eksisting)
│   ├── scripts.py                       # CLI `beijing-pm25` (+ sub-perintah baru `web` untuk produksi)
│   ├── domain/                          # [MURNI - Eksisting] features.py, models.py, metrics.py
│   ├── io/                              # [I/O - Eksisting] repositories.py, tracking.py
│   ├── application/                     # [ORKESTRASI - Eksisting] training_pipeline.py, inference_service.py
│   ├── web/                             # [EKSISTING - Utuh] Modul Streamlit cadangan
│   └── api/                             # [BARU] Lapisan Backend REST FastAPI Super-Ringan
│       ├── __init__.py
│       ├── schemas.py                   # Kontrak Pydantic v2 untuk seluruh payload JSON API
│       ├── state.py                     # Cache dataset, ringkasan EDA, & lazy-loader model bebas Streamlit
│       ├── routes.py                    # Endpoint /api/home, /api/report, /api/episodes, /api/predict, /api/ram
│       └── server.py                    # Factory FastAPI + CORS dev + static mount `frontend/dist`
│
├── tests/
│   ├── ...                              # 15+ unit test eksisting tetap lulus
│   └── test_api.py                      # [BARU] Pengujian kontrak endpoint FastAPI, anti-leakage, & lazy RAM
│
├── PRD.md                               # [BARU] Dokumen Spesifikasi Produk ini
├── TASKS.md                             # [BARU] Rincian orkestrasi tahapan implementasi
├── AGENTS.md                            # Kontrak arsitektur proyek & pencegahan kebocoran data
├── GLOSARIUM.md                         # Sumber kamus istilah bahasa Indonesia (diparse otomatis oleh API)
├── streamlit_app.py                     # Entrypoint Streamlit lama (tetap berfungsi)
└── pyproject.toml                       # Tambahan optional-dependency `api = ["fastapi", "uvicorn"]`
```

---

## 4. Sistem Desain & Arsitektur Navigasi (Folio Design System)

### 4.1 Identitas Visual Editorial
- **Tipografi**: `Geist` untuk teks naratif & judul besar yang tajam; `Geist Mono` + `font-variant-numeric: lining-nums tabular-nums` untuk seluruh angka metrik, jam, tabel, dan sumbu grafik agar sejajar vertikal sempurna.
- **Geometri & Tata Letak**: Sudut tajam **`0px` (`border-radius: 0`)**, garis pemisah tegas `1px solid var(--ink)`, dan tata letak majalah dua halaman (**12-Column Spined Spread** dengan garis tulang tengah vertikal pada layar desktop).
- **7 Tema Warna WCAG 2.2 AA Instan (`0 ms`)**: Disimpan di `localStorage` dan dapat diganti kapan saja melalui tombol **Panel Kontrol** di pojok kanan atas tanpa memuat ulang data:
  1. `Lavender Press` (Default — Kertas ungu-abu sejuk `#E8E6EF`, aksen violet & vermilion)
  2. `Newsprint` (Kertas koran hangat `#F0EADB`, tinta biru tua & merah bata)
  3. `Night Edition` (Mode gelap ramah mata `#121318`, pita amber `#F2B84B`)
  4. `Gazette Mono` (Hitam-putih monokrom kontras tinggi bergaya jurnal cetak)
  5. `Swiss Poster` (Putih hangat `#F3F1EC`, aksen merah poster Swiss & biru kobalt)
  6. `Forest Ochre` (Kertas krem organik `#EAE6D6`, hijau hutan & oker)
  7. `Riso Pastel` (Kertas risograph `#F7F2E8`, biru cetak, magenta, & hijau teal)

### 4.2 Struktur Navigasi Pita Atas (*Top Folio Band*)
Pita header setinggi `40px` yang selalu menempel di atas layar (*sticky*) memuat:
- **Kiri**: Nomor folio halaman & tombol **3 Halaman Utama** yang berpindah instan tanpa reload halaman (*client-side view switch* dengan dukungan URL hash/path `#beranda`, `#data`, `#ramal`):
  1. **`01 Beranda`** *(Cerita & Penjelasan Proyek)*
  2. **`02 Data & Laporan`** *(Laporan Eksplorasi & Evaluasi Panjang)*
  3. **`03 Uji Coba Ramal`** *(Simulator Prediksi Interaktif)*
- **Tengah / Kanan Kontekstual**: Saat berada di halaman **`02 Data & Laporan`**, muncul **lompatan seksi bernomor `01 .. 08`** dengan lingkaran penanda aktif + bilah progres baca (*scroll progress bar*) dan pintasan keyboard `J` / `K`.
- **Pojok Kanan**: Tombol **`Panel Kontrol`** yang membuka laci samping (`<dialog>`) berisi:
  1. Pemilih **7 Tema Warna** (dengan kartu pratinjau CSS mini).
  2. **Monitor Memori RAM Model** (*Lazy-Load Status*: menampilkan berapa dari 7 model yang sedang aktif di RAM + tombol **Bersihkan Cache RAM**).
  3. **Pencarian Cepat Glosarium** (memuat istilah dari `GLOSARIUM.md` tanpa perlu meninggalkan halaman yang sedang dibaca).

---

## 5. Spesifikasi Fungsional 3 Halaman Utama

### Halaman 1 — `Beranda` (Storytelling & Penjelasan Ramah Awam)
Dirancang agar orang yang belum pernah belajar *machine learning* langsung paham masalah, cara kerja, kejujuran eksperimen, dan hasil utamanya dalam 5 bab pendek:

1. **Bab 01 · Masalah Nyata di Udara Beijing (Hero & KPI Utama)**
   - Judul naratif lugas: mengapa partikel debu mikroskopis **PM2.5** (`<= 2,5 mikrometer`, 30× lebih tipis dari rambut manusia) berbahaya karena menembus paru-paru hingga aliran darah, dan mengapa warga kota membutuhkan **peringatan dini 1 hingga 6 jam sebelum badai kabut asap tiba**.
   - Dilengkapi toggle cepat **` Ramalan 1 Jam (t)` vs `Ramalan 6 Jam (t..t+5)`** yang memperbarui 4 angka KPI raksasa (*count-up numerals*):
     - Rata-rata Meleset Terbaik (`MAE 11,19 µg/m³` oleh `TimesFM v3.0 + Kovariat` pada H=1).
     - Ketepatan Deteksi Alarm Darurat `> 150 µg/m³` (`96,44%`).
     - Rentang Rekaman Cuaca (`43.800 Jam` / 5 tahun penuh `2010–2014`).
     - Jam Uji Murni Sensor Asli (`8.661 Jam` di tahun `2014` tanpa rekayasa angka).
2. **Bab 02 · Mengenal 6 Tingkat Bahaya Udara (Skala US EPA vs Standar Tiongkok & WHO)**
   - Visualisasi pita proporsional interaktif 6 level US EPA (*Baik* `0–9` s.d. *Berbahaya* `> 225,4 µg/m³`) lengkap dengan arti kesehatan praktis (kapan aman berolahraga, kapan wajib masker N95, kapan sekolah harus ditutup) dan perbandingan konteks standar lokal Beijing/WHO.
3. **Bab 03 · Aturan Emas: "Dilarang Mengintip Masa Depan" (*Zero Data Leakage*)**
   - Diagram visual 3 langkah yang menjelaskan kepada orang awam mengapa banyak proyek AI gagal di dunia nyata dan bagaimana proyek ini menjaganya tetap jujur:
     - **Potong Waktu Secara Berurutan**: Belajar dari `2010–2012` (`60%`), latihan ujian di `2013` (`20%`), dan ujian akhir sesungguhnya di `2014` (`20%`) — data tidak pernah diacak.
     - **Sensor Mati Tidak Boleh Dikarang**: Saat alat sensor Kedubes AS mati sesaat di tahun uji 2014, sistem dilarang menarik garis lurus dari masa depan; nilai ujian **hanya dihitung pada jam ketika sensor benar-benar menyala (`is_observed == True`)**.
     - **Batas Pandang Kausal**: Untuk menebak polusi pukul `14:00`, model hanya diizinkan melihat riwayat cuaca dan polusi hingga pukul `13:00` (`24 jam` ke belakang untuk ML lokal; `512 jam` / ~3 minggu ke belakang untuk `TimesFM`).
4. **Bab 04 · Scrollytelling Interaktif: "Bagaimana 7 Pendekatan AI Ini Berpikir?"**
   - Menggunakan komponen **Sticky Scrollytelling** khas Folio: kolom kiri berisi kartu cerita langkah demi langkah saat pembaca menggulir layar, sementara kolom kanan menahan grafik perbandingan interaktif yang menyorot kelompok model terkait:
     - *Langkah 1 — Tebakan Paling Sederhana (`Naive Persistence`)*: *"Polusi jam depan pasti sama dengan jam sekarang."* Sangat cepat dan mengejutkan sulit dikalahkan saat cuaca tenang, tetapi gagal total saat angin kencang tiba-tiba datang.
     - *Langkah 2 — Rumus Garis & Tim Pohon Keputusan (`Ridge`, `DecisionTree`, `RandomForest`, `HistGradientBoosting`)*: Belajar langsung dari 456 petunjuk cuaca Beijing (suhu, kelembapan, arah angin). `HistGradientBoosting` menyusun ratusan pohon koreksi bertingkat yang sangat ringan (`< 1 MB`) dan paling jitu menebak kategori EPA harian (`80,73%`).
     - *Langkah 3 — Model Fondasi Raksasa (`TimesFM v3.0 Zero-Shot` & `+ 16 Kovariat`)*: AI berkapasitas 330 juta parameter dari Google Research yang sudah membaca ratusan juta pola deret waktu dunia. Saat diberi tambahan 16 petunjuk cuaca & kalender Beijing (`+ Kovariat`), model ini menjadi **Juara #1 Keseluruhan** sekaligus memberi **rentang keyakinan `P10–P90`** (batas optimis–pesimis).
5. **Bab 05 · Ringkasan Temuan & Pintu Eksplorasi**
   - Kesimpulan jujur tentang *trade-off* kecepatan vs akurasi (`HistGradientBoosting` `0,09 detik` vs `TimesFM + Kovariat` paling akurat namun berbobot besar), diikuti dua tombol navigasi editorial menuju **`02 Data & Laporan`** atau **`03 Uji Coba Ramal`**.

---

### Halaman 2 — `Data & Laporan` (Long-Scroll Editorial Report `01 .. 08`)
Halaman laporan jurnalisme data interaktif bergaya majalah **Folio** lengkap dengan navigasi seksi `01..08` di pita atas, tombol lipat **`Lihat tabel data`** di bawah setiap gambar, serta dukungan keyboard penuh:

| Seksi | Pola Grafik Folio | Konten Statistik & Cerita Data PM2.5 Beijing |
| :---: | :--- | :--- |
| **01** | **Interactive Unit Matrix** (`365 kotak` animasi `translate3d`) | **Potret 365 Hari Beijing Tahun 2014**: Setiap kotak mewakili 1 hari di tahun uji 2014. Klik tombol filter untuk mengelompokkan ulang kotak secara animasi berdasarkan *Semua Hari*, *6 Kategori US EPA*, *4 Musim*, atau *Hari Darurat Alarm (>150 µg/m³)*. |
| **02** | **100% Stacked Bar + Sortable Table** *(Cross-highlighting)* | **Anatomi 43.800 Jam & 19 Petunjuk Cuaca**: Bar proporsi pembagian `Train (60%) / Val (20%) / Test (20%)` & rasio sensor menyala (`95,3%`) vs celah kosong, dipasangkan dengan tabel kamus 19 fitur cuaca dalam bahasa awam. |
| **03** | **Animated Dumbbell Chart** *(Urutkan berdasarkan 1 Jam, 6 Jam, atau Selisih)* | **Seberapa Jauh Akurasi Turun dari 1 Jam ke 6 Jam ke Depan?**: Membandingkan pergeseran error (`MAE` / `RMSE`) seluruh 7 model dari ramalan `H+1` (1 jam) ke `H+6` (6 jam), plus mode lihat peningkatan `TimesFM Zero-Shot -> + Kovariat`. |
| **04** | **Filtered Rotated-Numeral KPI Bars** *(Angka raksasa berputar khas Folio)* | **Ujian di 4 Rezim Cuaca Beijing**: Filter interaktif (*Semua Kondisi*, *Badai Kabut Asap >300*, *Sapu Bersih Angin Barat Laut*, *Udara Bersih Musim Panas*) yang menggerakkan tinggi bar & angka berputar untuk memperlihatkan keunggulan model atas tebakan Naive. |
| **05** | **Scroll Timeline + Zoomable Hourly Curve Explorer** | **Menelusuri Episode Badai & Sapuan Angin 2014**: Garis tren musiman dengan penanda episode penting yang bisa diklik, dipadukan dengan penjelajah kurva per jam (`Aktual Sensor vs Prediksi Model` + pita bayangan `P10–P90 TimesFM`) dan kotak **Diagnosis Rezim Otomatis**. |
| **06** | **Sortable Crosshair Heatmap + Threshold Slider** | **Peta Panas Pengendali Polusi & Matriks Horizon**: Mode 1 menampilkan korelasi Spearman fitur cuaca terhadap PM2.5 (khusus *Train* `2010–2012`, membuktikan angin Barat Laut menyapu polusi & kelembapan menahan kabut asap); Mode 2 menampilkan matriks error `7 Model × H+1..H+6` lengkap dengan slider penyaring nilai. |
| **07** | **10×10 Waffle Lattice + Diverging Bars** | **Proporsi Udara Sehat vs Bahaya & Kejujuran Pita Prediksi**: Kotak 10×10 (per 100 jam di Beijing, berapa jam udara aman vs berbahaya, atau berapa jam jatuh tepat di dalam pita keyakinan `P10–P90` TimesFM `~80/100`), disertai grafik batang dua arah (*meramal terlalu rendah vs terlalu tinggi*). |
| **08** | **Live OLS Scatter Plot + Searchable Leaderboard Table + CSV** | **Kedekatan Tebakan & Papan Peringkat Lengkap**: Plot sebar *Aktual vs Prediksi* dengan kalkulasi garis regresi & `R²` langsung saat model/musim difilter, ditutup dengan tabel komparasi lengkap seluruh 7 model (dilengkapi *inline bar*, *sparkline* degradasi `H+1..H+6`, studi ablasi Validation 2013, pencarian, pengurutan kolom, dan tombol **Unduh CSV ↓**). |

---

### Halaman 3 — `Uji Coba Ramal` (Dedicated Interactive Forecast Playground Spread)
Satu halaman penuh bergaya meja kerja editorial dua kolom (`Panel Skenario & Cuaca` di kiri, `Grafik Lintasan Ramalan + Keputusan Kesehatan US EPA` di kanan):

1. **Tiga Mode Eksperimen Intuitif**:
   - **Mode A · Kejadian Nyata 2014**: Pilih dari 6 skenario nyata yang sudah dikurasi dengan cerita singkat (*Badai Kabut Asap 25 Feb*, *Sapu Bersih Angin Barat Laut 12 Okt*, *Lonjakan Malam 20 Nov*, *Siang Cerah Musim Panas 4 Agu*, dll.) atau pilih tanggal & jam bebas sepanjang 2014. Mendukung penuh mode **`1 Jam (t)`** maupun **`6 Jam ke Depan (t s.d. t+5)`**.
   - **Mode B · Simulasi "Bagaimana Jika?" (Ubah Cuaca)**: Satu klik resep cuaca instan (*"Angin Kencang Barat Laut 15 m/s"*, *"Udara Tenang & Sangat Lembap"*, *"Hujan Beruntun 6 Jam"*, *"Lonjakan Polusi +120 µg/m³"*) atau geser slider manual (`PM2.5 jam lalu`, `Arah & Kecepatan Angin`, `Suhu`, `Titik Embun`, `Tekanan Udara`, `Jam Hujan`) untuk melihat bagaimana masing-masing model bereaksi terhadap perubahan fisika atmosfer.
   - **Mode C · Uji Tebak Buta Kalender (Murni Belajar 2010–2012)**: Membuktikan seberapa jauh model bisa menebak pola harian 24 jam penuh (`00:00–23:00`) di tahun 2014 **hanya dari tanggal & jam kalender** tanpa diberi satu pun angka sensor 2013/2014, lalu dibandingkan dengan fakta sensor asli.
2. **Pemilih Model Hemat Memori (*Lazy-Load*)**:
   - Pengguna mencentang model yang ingin diadu (default: `TimesFM v3.0 (+ Kovariat)`, `HistGradientBoosting`, `Naive Persistence`).
   - Tersedia opsi lanjutan (default *off* demi menjaga RAM tetap ringan): *"Jalankan PyTorch TimesFM 330M langsung saat simulasi ubah cuaca"* (jika tidak dicentang, sistem memakai aproksimasi *Fast Cache + Delta* instan `0 MB`).
3. **Output Visual & Penjelasan Keputusan Awam**:
   - **Grafik Lintasan 24 Jam Riwayat + Titik/Kurva Ramalan**: Dilengkapi pita zona warna US EPA, garis batas alarm `150 µg/m³`, rentang ketidakpastian `P10–P90`, serta bintang penanda angka aktual sensor asli (jika tersedia).
   - **Kartu Status Kesehatan & Tindakan Kebijakan US EPA**: Menampilkan kategori kualitas udara hasil ramalan, dampak bagi warga & kelompok rentan, serta rekomendasi kebijakan publik (apakah alarm kota `> 150 µg/m³` harus dibunyikan).
   - **Tabel Rincian Selisih Antar-Model**: Membandingkan angka tebakan tiap model terhadap sensor asli beserta predikat akurasi sederhana (*Sangat akurat*, *Cukup dekat*, *Meleset jauh*).

---

## 6. Kontrak Endpoint Backend (`src/beijing_pm25/api/`)

Seluruh endpoint bersifat *read-only* terhadap dataset/artefak (kecuali pengosongan cache RAM) dan mematuhi protokol *Zero Data Leakage*:

| Metode & Path | Fungsi & Sumber Data | Target Latensi |
| :--- | :--- | :---: |
| `GET /api/health` | Status server, ketersediaan laporan `H=1` & `H=6`, serta ketersediaan paket opsional `timesfm`. | `< 5 ms` |
| `GET /api/bootstrap` | Payload ringkas awal untuk **Beranda** & metadata umum: KPI `H=1` & `H=6`, definisi 6 tier US EPA, profil ringkas 7 model, dan daftar skenario/preset. | `< 15 ms` |
| `GET /api/report` | Payload teragregasi untuk **Data & Laporan (`01..08`)**: matriks 365 hari 2014, proporsi split & sensor, kamus 19 fitur, dumbbell `H+1 vs H+6`, skor 4 rezim cuaca, korelasi Spearman *Train*, waffle EPA & PICP, sampel scatter Aktual vs Prediksi, leaderboard lengkap, & tabel ablasi. | `< 25 ms` (di-cache di memori) |
| `GET /api/episodes` | Query `?start=YYYY-MM-DD&end=YYYY-MM-DD&horizon=1|6&step=1..6`: mengembalikan deret waktu per jam tahun 2014, prediksi seluruh model, kuantil `P10/P90`, serta hasil `diagnose_date_range()` pada jam `is_observed == True`. | `< 30 ms` |
| `GET /api/glossary` | Mem-parse `GLOSARIUM.md` menjadi JSON terstruktur per kategori untuk fitur pencarian istilah cepat di Panel Kontrol. | `< 10 ms` |
| `POST /api/predict` | Menjalankan prediksi **Uji Coba Ramal** (Mode `historical`, `what_if`, atau `blind_train`, horizon `1` atau `6`) hanya untuk model yang dipilih via *lazy-loading*. | `< 40 ms` (sklearn / cache) |
| `GET /api/memory` | Melaporkan daftar model yang saat ini menghuni cache RAM server. | `< 5 ms` |
| `POST /api/memory/clear` | Mengosongkan cache model `.joblib` / PyTorch di RAM dan memicu `gc.collect()` agar hemat memori di server cloud kecil. | `< 15 ms` |

---

## 7. Anggaran Performa, Hosting, & Gerbang Kualitas (Definition of Done)

1. **Anggaran Ukuran & Kecepatan**:
   - Ukuran total hasil build `frontend/dist/` (di luar font web): **`< 250 KB`** (`0` dependensi charting eksternal).
   - Konsumsi RAM awal server FastAPI (`uv run beijing-pm25 web`): **`~100–150 MB`** sebelum model berat dipanggil.
   - Mode satu perintah produksi: setelah `npm run build` di `frontend/`, perintah `uv run beijing-pm25 web --port 8000` menyajikan antarmuka web sekaligus API `/api/*` dalam satu proses tunggal (siap di-deploy ke **Hugging Face Spaces Docker 16 GB Free Tier** maupun layanan container 512 MB dengan fitur *Clear RAM*).
2. **Kepatuhan Ketat `AGENTS.md`**:
   - `import beijing_pm25` dan `import beijing_pm25.api` bebas efek samping saat *import* (tidak membaca CSV atau memuat model pada waktu import).
   - Evaluasi metrik pada Validation dan Test **100% disaring dengan `is_observed == True`**.
   - `beijingpm25new.ipynb` dan `streamlit_app.py` tetap utuh dan lulus pengujian yang sudah ada.
   - Seluruh pemeriksaan kualitas lulus bersih:
     - `uv run ruff format --check src tests`
     - `uv run ruff check src tests`
     - `uv run ty check src`
     - `uv run pytest`
     - `npm --prefix frontend run build` (`tsc --noEmit` + `vite build`)
     - `uv build`
   - `git status` bersih dari artefak build sementara (`frontend/node_modules/`, `frontend/dist/`, `.venv/`, `dist/`, `artifacts/`).
