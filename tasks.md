# TASKS.md — Rencana Orkestrasi Redesign Web Editorial Folio × FastAPI
## Prakiraan & Cerita Data Kualitas Udara PM2.5 Beijing (Bahasa Indonesia · Ultra-Light)

> **Acuan Utama**: Seluruh tugas di bawah mengimplementasikan spesifikasi di [`PRD.md`](./PRD.md) dan wajib mematuhi kontrak arsitektur serta protokol *Zero Data Leakage* di [`AGENTS.md`](./AGENTS.md).
>
> **Status Fondasi Proyek (Telah Selesai & Wajib Dijaga Utuh)**:
> - [x] **Pipeline Inti CRISP-DM × MLOps (`Tahap A–E`)**: `beijingpm25new.ipynb` (7 bagian linier) + paket `src/beijing_pm25/` (`domain/`, `io/`, `application/`, `config.py`, `scripts.py`) + 7 model `H=1` (`1 Jam`).
> - [x] **Ekstensi Multi-Horizon (`H=6`, `t s.d. t+5`)**: Artefak terlatih & laporan evaluasi per-horizon di `artifacts/h6/`.
> - [x] **Aplikasi Streamlit Cadangan (`Tahap F`)**: `streamlit_app.py` & `src/beijing_pm25/web/` tetap dipertahankan **tanpa dihapus atau dirusak**.

---

## Peta Orkestrasi & Ketergantungan Antar-Fase (Execution DAG)

```text
[Phase 0: Hygiene & Dependencies]
       │
       ├───────────────────────────────────────────┐
       ▼                                           ▼
[Phase 1: FastAPI Backend & Lazy State]     [Phase 2: Frontend Shell, 7 Themes & Router]
  (src/beijing_pm25/api/ + CLI `web`)         (frontend/ Vite + TS + Folio Design System)
       │                                           │
       └─────────────────────┬─────────────────────┘
                             ▼
              ┌──────────────┼──────────────┐
              ▼              ▼              ▼
       [Phase 3: View 1] [Phase 4: View 2] [Phase 5: View 3]
        1. Beranda        2. Data & Laporan 3. Uji Coba Ramal
        (Storytelling)    (8 Spreads SVG)   (Simulator & EPA)
              └──────────────┼──────────────┘
                             ▼
       [Phase 6: Single-Command Build, Tests & Quality Gate]
```

### Aturan Orkestrasi & Batasan Negatif (*Strict Constraints*)
1. **Tanpa Efek Samping Saat Import**: `import beijing_pm25.api` dilarang membaca CSV/Parquet atau memuat model `.joblib` pada waktu *import*. Gunakan *lazy singleton / factory* saat endpoint dipanggil.
2. **Zero Data Leakage & Evaluasi Jujur**: Korelasi fitur EDA wajib murni pada `split == "train"` & `is_observed == True`; seluruh metrik evaluasi Validation/Test wajib disaring dengan `is_observed == True`; input fitur model mematuhi *Serving Feature Boundary* (`<= t-1`).
3. **Zero Heavy Frontend Chart Libraries**: Dilarang menginstal Plotly, Chart.js, Recharts, ECharts, atau React di `frontend/`. Gunakan **Vanilla TypeScript + SVG + HTML5 Canvas + CSS Custom Properties** seperti referensi **Folio** agar hasil build `< 250 KB` dan pergantian 7 tema berjalan `0 ms`.
4. **Bahasa Indonesia Ramah Awam & Bebas *Slop***: Tulis penjelasan dalam Bahasa Indonesia sehari-hari yang jernih, tanpa jargon mengintimidasi di permukaan, **0 emoji dekoratif**, tanpa kalimat promosi AI klise, dan tanpa membungkus paragraf cerita biasa di dalam kotak kartu (*no card bloat*).
5. **Git Safety**: Jangan pernah menjalankan `git commit` atau `git push` tanpa instruksi eksplisit pengguna.

---

## Phase 0: Persiapan Workspace, `.gitignore`, & Dependensi Ringan
*Tujuan: Menyiapkan fondasi paket backend opsional `api` dan kebersihan repositori sebelum menulis kode.*

- [ ] **0.1 Pembaruan `pyproject.toml` (Grup Opsional `api`)**
  - Tambahkan optional dependency `api = ["fastapi>=0.115.0", "uvicorn>=0.34.0"]` dan `httpx>=0.28.0` ke grup `dev` (untuk `fastapi.testclient.TestClient` di `pytest`).
  - Tambahkan aturan ignore panjang baris teks naratif Indonesia `"src/beijing_pm25/api/**" = ["E501"]` bila diperlukan, selaras dengan `src/beijing_pm25/web/**`.
  - Sinkronkan `uv.lock` dengan `uv sync --all-groups --extra web --extra api`.
- [ ] **0.2 Pembaruan `.gitignore` untuk Artefak Frontend**
  - Tambahkan `frontend/node_modules/`, `frontend/dist/`, dan `*.tsbuildinfo` ke `.gitignore` agar `git status` selalu bersih dari file build sementara.

---

## Phase 1: Backend FastAPI & Manajemen Memori Lazy-Load (`src/beijing_pm25/api/`)
*Tujuan: Mengekspos seluruh statistik EDA, benchmark 7 model (`H=1` & `H=6`), kurva episode 2014, glosarium, dan mesin simulasi prediksi dalam format JSON berlatensi `< 15–30 ms` tanpa ketergantungan pada Streamlit.*

- [ ] **1.1 State & Lazy Model Registry Bebas Streamlit (`src/beijing_pm25/api/state.py`)**
  - Buat kelas/layanan `ApiRuntimeState` (diinisialisasi secara *lazy* dari `AppConfig`):
    - Cache memori satu kali untuk dataset bersih, leaderboard `H=1` & `H=6`, metrik EPA, tabel per-horizon `H+1..H+6`, tabel ablasi `TimesFM` Validation 2013, dan kamus `GLOSARIUM.md`.
    - *Lazy-loader* terpisah per model `.joblib` (`HistGradientBoosting`, `RandomForest`, `Ridge`, `DecisionTree`) untuk `H=1` dan `H=6`, serta model *Blind Calendar Train-Only* (`2010–2012`).
    - Penanganan hemat RAM untuk `TimesFM v3.0`: pembacaan instan dari cache `.parquet` (`0 MB` PyTorch) pada waktu historis dan aproksimasi *Fast Cache + Delta* saat slider cuaca diubah (dengan dukungan opsional PyTorch live hanya bila paket `timesfm` tersedia dan diminta eksplisit).
    - Metode `get_memory_status()` dan `clear_model_cache()` (mengosongkan dictionary model + `gc.collect()`).
- [ ] **1.2 Agregasi Statistik Editorial untuk Folio (`src/beijing_pm25/api/state.py`)**
  - Hitung dan simpan di memori payload siap-pakai untuk seluruh grafik Folio:
    - Ringkasan **365 Hari Tahun Uji 2014** (rata-rata & puncak PM2.5 harian, kategori US EPA, musim, status alarm `> 150 µg/m³`).
    - Statistik pembagian kronologis (`Train / Val / Test`), kelengkapan sensor (`is_observed`), distribusi histogram (asli & `log1p`), proporsi 100 kotak **Waffle EPA** & cakupan kalibrasi kuantil **`PICP P10–P90`**, serta balans bias *under/over-prediction* tiap model.
    - Matriks korelasi Spearman fitur cuaca murni pada `Train (2010–2012)` (`is_observed == True`).
    - Skor perbandingan 7 model pada **4 Rezim Cuaca Beijing** (*Semua Jam Asli*, *Badai Kabut Asap >300 µg/m³*, *Sapu Bersih Angin Barat Laut |Δ|>30 µg/m³*, *Musim Panas Bersih*) untuk komponen *Rotated KPI Bars*.
    - Sampel terstratifikasi bersih *Aktual vs Prediksi* untuk kalkulasi garis regresi OLS instan di browser.
- [ ] **1.3 Skema Pydantic Ketat (`src/beijing_pm25/api/schemas.py`)**
  - Definisikan model request/response `pydantic.BaseModel` (`HealthResponse`, `BootstrapResponse`, `ReportPayloadResponse`, `EpisodeQueryResponse`, `PredictRequest`, `PredictResponse`, `MemoryStatusResponse`, `GlossaryResponse`).
- [ ] **1.4 Endpoint REST & Static File Hosting (`src/beijing_pm25/api/routes.py` & `server.py`)**
  - Implementasikan seluruh endpoint sesuai kontrak Bagian 6 `PRD.md` (`/api/health`, `/api/bootstrap`, `/api/report`, `/api/episodes`, `/api/glossary`, `/api/predict`, `/api/memory`, `/api/memory/clear`).
  - Konfigurasikan `create_app()` agar otomatis menyajikan `frontend/dist/` pada root `/` apabila direktori build sudah tersedia (sehingga produksi cukup 1 server tunggal).
- [ ] **1.5 Sub-Perintah CLI `beijing-pm25 web` (`src/beijing_pm25/scripts.py`)**
  - Tambahkan sub-perintah `uv run beijing-pm25 web --host 127.0.0.1 --port 8000` untuk menjalankan server aplikasi secara langsung dari CLI resmi paket.

---

## Phase 2: Fondasi Frontend Folio, 7 Tema Warna, & Shell Navigasi 3 Halaman (`frontend/`)
*Tujuan: Membangun kerangka kerja Vite + TypeScript super-ringan yang mewarisi 100% presisi tipografi, warna, aksesibilitas, dan interaksi dari referensi `Folio`.*

- [ ] **2.1 Inisialisasi Proyek `frontend/` Bebas Bloat**
  - Siapkan `frontend/package.json` (hanya `vite` & `typescript` pada `devDependencies`, **0 runtime dependencies**), `tsconfig.json` (`strict: true`), `vite.config.ts` (proxy `/api` ke `http://127.0.0.1:8000`), dan `index.html` berbahasa `id` dengan pemuat awal tema `localStorage` bebas kedip (*no FOUC*) serta font `Geist` & `Geist Mono`.
- [ ] **2.2 Sistem Token CSS & 7 Tema WCAG 2.2 AA (`frontend/src/styles/`)**
  - Porting penuh blok CSS variabel Folio (`tokens.css`, `layout.css`, `components.css`): 7 tema warna (*Lavender Press*, *Newsprint*, *Night Edition*, *Gazette Mono*, *Swiss Poster*, *Forest Ochre*, *Riso Pastel*), dukungan View Transitions API & `prefers-reduced-motion`, tipografi `tabular-nums`, dan tata letak majalah **12-Column Spined Spread** bersudut `0px`.
- [ ] **2.3 Komponen Inti Bersama (`frontend/src/components/`)**
  - `header-band.ts`: Pita atas lengket (`40px`) dengan **3 tombol halaman utama** (`01 Beranda`, `02 Data & Laporan`, `03 Uji Coba Ramal`), indikator seksi kontekstual `01..08` + *scroll progress bar* (aktif saat di halaman *Data & Laporan*), dan tombol `Panel Kontrol`.
  - `control-panel.ts`: Laci samping `<dialog>` aksesibel yang memuat: (a) kartu pemilih **7 Tema Warna**, (b) **Monitor Memori RAM Model** live + tombol *Bersihkan Cache RAM*, dan (c) **Kamus Istilah (Glosarium)** dengan kotak pencarian instan.
  - `tooltip.ts`, `figure-caption.ts` (label `GAMBAR 0X` + tombol aksesibilitas `Lihat tabel data`), dan `epa-badge.ts` (status warna & rekomendasi 6 level US EPA).
- [ ] **2.4 Klien API & Router 3 Halaman (`frontend/src/api.ts`, `types.ts`, `main.ts`)**
  - Buat router berbasis hash/history ringan (`#beranda`, `#data`, `#ramal`) dengan perpindahan instan tanpa reload halaman, pengelolaan fokus aksesibilitas, dan shortcut keyboard (`J`/`K` antar-seksi, `Escape` tutup dialog).

---

## Phase 3: Halaman 1 — `01 Beranda` (Storytelling & Penjelasan Proyek Ramah Awam)
*Tujuan: Menyajikan cerita utuh yang membuat orang awam langsung paham apa itu PM2.5, mengapa sistem ini jujur tanpa bocor data, bagaimana 7 model bekerja, dan siapa pemenangnya.*

- [ ] **3.1 Bab 01 · Hero Cerita Masalah & 4 Angka KPI Utama (`home-view.ts`)**
  - Tulis pembuka naratif yang membumi tentang bahaya partikel mikroskopis PM2.5 di Beijing dan pentingnya peringatan dini 1–6 jam ke depan.
  - Sediakan toggle `Ramalan 1 Jam (t)` vs `Ramalan 6 Jam (t..t+5)` yang menganimasikan 4 KPI utama (*count-up numerals*): kesalahan rata-rata terbaik (`MAE`), akurasi alarm bahaya `> 150 µg/m³`, total jam rekaman cuaca (`43.800`), dan jam uji sensor asli (`8.661`).
- [ ] **3.2 Bab 02 · Panduan Visual 6 Tingkat Kualitas Udara US EPA vs Standar Lokal/WHO**
  - Bangun pita skala proporsional interaktif 6 level US EPA (`Baik` s.d. `Berbahaya`) yang saat diklik/disorot menampilkan arti kesehatan praktis bagi warga serta tindakan kebijakan kota, disertai konteks perbandingan standar Beijing & WHO.
- [ ] **3.3 Bab 03 · Visualisasi "Aturan Larangan Mengintip Masa Depan" (*Zero Data Leakage*)**
  - Rancang spread edukatif 3 kolom + pita linimasa `2010–2014` yang menerjemahkan konsep *Chronological Split*, *Causal Imputation & Filter `is_observed == True`*, serta *Serving Feature Boundary* ke bahasa sehari-hari yang mudah dicerna.
- [ ] **3.4 Bab 04 · Sticky Scrollytelling: "Bagaimana 7 Pendekatan AI Ini Berpikir?" (`scrolly-models.ts`)**
  - Implementasikan kolom kiri 3 langkah cerita bergulir (*Langkah 01: Tebakan Jam Lalu `Naive`*, *Langkah 02: Rumus Garis & Tim Pohon Lokal `Ridge`..`HistGradientBoosting`*, *Langkah 03: Model Fondasi Raksasa Google `TimesFM v3.0 Zero-Shot & + 16 Kovariat`*) yang tersinkronisasi melalui `IntersectionObserver` dengan grafik SVG lengket di kolom kanan (menyorot kelompok model aktif, perbandingan error vs kecepatan inferensi, dan tombol *Lihat tabel data*).
- [ ] **3.5 Bab 05 · Ringkasan Keputusan & Jembatan Navigasi**
  - Sajikan kesimpulan praktis kapan memakai `TimesFM v3.0 (+ Kovariat)` vs `HistGradientBoosting` vs `RandomForest`, dilengkapi tombol transisi langsung ke **`02 Data & Laporan`** dan **`03 Uji Coba Ramal`**.

---

## Phase 4: Halaman 2 — `02 Data & Laporan` (Long-Scroll Editorial Report `01..08`)
*Tujuan: Menghidupkan seluruh komponen grafik interaktif khas Folio dengan data asli Beijing PM2.5 tanpa pustaka charting eksternal.*

- [ ] **4.1 Seksi 01 & 02 · Potret 365 Hari 2014 & Anatomi Dataset (`unit-matrix.ts`, `stacked-bar.ts`)**
  - **Seksi 01**: Matriks SVG **365 kotak** (1 kotak = 1 hari di tahun uji 2014) yang bermorfosis mulus via `translate3d` saat difilter berdasarkan *Semua Hari*, *6 Kategori US EPA*, *4 Musim*, atau *Hari Alarm >150 µg/m³*.
  - **Seksi 02**: Bar proporsi 100% pembagian waktu (`Train 60% / Val 20% / Test 20%`) & keutuhan sensor (`is_observed`), dipasangkan dengan tabel kamus 19 fitur cuaca yang bisa diurutkan dan melakukan *cross-highlight*.
- [ ] **4.2 Seksi 03 & 04 · Pergeseran Horizon & Ketangguhan di 4 Rezim Cuaca (`dumbbell.ts`, `rotated-kpi-bars.ts`)**
  - **Seksi 03**: Grafik **Dumbbell** animasi yang membandingkan lonjakan error dari `1 Jam (H+1)` ke `6 Jam (H+6)` (serta toggle komparasi `Zero-Shot` vs `+ Kovariat`) dengan pengurutan live.
  - **Seksi 04**: Spread ikonik **Rotated-Numeral KPI Bars** dengan angka raksasa bergulir yang membandingkan ketangguhan model saat difilter pada *Semua Jam*, *Badai Kabut Asap Ekstrem*, *Sapu Bersih Angin Barat Laut*, dan *Udara Bersih Musim Panas*.
- [ ] **4.3 Seksi 05 · Linimasa Episode Kritis & Penjelajah Kurva Per Jam 2014 (`timeseries-canvas.ts`)**
  - Bangun komponen grafik deret waktu berkecepatan tinggi (Canvas/SVG bertoken CSS Folio, mendukung 8.760 titik jam tanpa lag) lengkap dengan pemilih 4 episode terkenal + rentang tanggal kustom 2014, pilihan horizon `H+1..H+6`, toggle model, pita bayangan ketidakpastian `P10–P90 TimesFM`, zoom drag, hover crosshair terpadu, dan panel **Diagnosis Rezim Otomatis**.
- [ ] **4.4 Seksi 06 & 07 · Peta Panas Korelasi/Horizon & Waffle Kejujuran Model (`heatmap.ts`, `waffle-diverging.ts`)**
  - **Seksi 06**: Tabel **Heatmap Crosshair** aksesibel keyboard dengan slider ambang batas & pengurutan kolom (toggle antara *Korelasi Cuaca Spearman Train 2010–2012* dan *Matriks Error 7 Model × Horizon H+1..H+6*).
  - **Seksi 07**: Kotak **10×10 Waffle** proporsi jam kualitas udara Beijing & kalibrasi cakupan pita `P10–P90 TimesFM` (`~80 dari 100 jam`), dipadukan dengan bar dua arah (*diverging bars*) kecenderungan tebakan terlalu rendah vs terlalu tinggi.
- [ ] **4.5 Seksi 08 · Plot Sebar Regresi OLS Live & Papan Peringkat Pencarian + CSV (`scatter-ols.ts`, `sparkline-table.ts`)**
  - **Plot Sebar OLS**: *Aktual Sensor vs Prediksi Model* dengan filter model/musim, bentuk marker berbeda per kategori EPA, serta pembacaan kemiringan garis (*slope*) dan `R²` secara *real-time*.
  - **Tabel Papan Peringkat Lengkap**: Mendukung toggle `1 Jam (H=1)`, `Agregat 6 Jam (H=6)`, dan `Studi Ablasi Kovariat TimesFM (Val 2013)`, dilengkapi pencarian teks, pengurutan kolom, *inline bar meter*, *sparkline* SVG `H+1..H+6`, penanda juara tiap metrik, dan tombol **Unduh CSV ↓**.

---

## Phase 5: Halaman 3 — `03 Uji Coba Ramal` (Dedicated Interactive Forecast Playground)
*Tujuan: Menghadirkan meja eksperimen ramalan polusi yang intuitif bagi orang awam sekaligus akurat secara fisika atmosfer dan hemat RAM.*

- [ ] **5.1 Tata Letak Meja Simulasi Editorial Dua Kolom (`playground-view.ts`)**
  - Kolom kiri untuk kontrol eksperimen terstruktur (tanpa tumpukan kartu berlebihan); kolom kanan lengket (*sticky*) untuk grafik lintasan ramalan, keputusan kesehatan US EPA, dan perbandingan angka antar-model.
- [ ] **5.2 Implementasi 3 Mode Eksperimen Lengkap**
  - **Mode A · Kejadian Nyata 2014**: Dropdown 6 skenario kurasi dengan penjelasan konteks cuaca awam + pemilih tanggal/jam bebas 2014 + toggle horizon `1 Jam (t)` vs `6 Jam (t..t+5)`.
  - **Mode B · Simulasi "Bagaimana Jika?" (Ubah Cuaca)**: Tombol cepat 5 resep cuaca (*Nilai Asli*, *Angin Kencang Barat Laut*, *Udara Tenang & Lembap*, *Hujan 6 Jam*, *Lonjakan Polusi +120*) + slider cuaca manual dengan terjemahan kondisi otomatis (*"Sangat lembap"*, *"Angin kencang"*, dll.).
  - **Mode C · Uji Tebak Buta Kalender (Murni Belajar 2010–2012)**: Simulasi kurva 24 jam penuh (`00:00–23:00`) murni dari fitur kalender tanpa satu pun data sensor 2013/2014, disandingkan pasca-prediksi dengan fakta aktual 2014.
- [ ] **5.3 Visualisasi Lintasan Ramalan, Kartu Keputusan US EPA, & Sinkronisasi RAM**
  - Render grafik riwayat 24 jam + titik/lintasan ramalan 1–6 jam ke depan berlatar zona bahaya US EPA, pita `P10–P90`, dan bintang aktual sensor.
  - Tampilkan **Kartu Rekomendasi Kesehatan & Kebijakan Publik US EPA** dalam bahasa Indonesia yang jelas, tabel skor kedekatan model, serta pembaruan otomatis indikator **Status Memori RAM** di Panel Kontrol setiap kali model baru dimuat secara *lazy*.

---

## Phase 6: Integrasi Produksi Satu Perintah, Pengujian Otomatis, & Gerbang Kualitas
*Tujuan: Memastikan seluruh aplikasi berjalan mulus dalam satu perintah, lulus semua tes otomatis, dan memenuhi seluruh Definition of Done `AGENTS.md`.*

- [ ] **6.1 Pengujian Otomatis Backend FastAPI (`tests/test_api.py`)**
  - Uji `GET /api/health`, `/api/bootstrap`, `/api/report`, `/api/episodes`, `/api/glossary`, `POST /api/predict` (ketiga mode + `H=1` & `H=6`), serta siklus *lazy-loading* `/api/memory` -> `/api/memory/clear`.
  - Pastikan `import beijing_pm25.api` bebas efek samping (*import smoke test*) dan seluruh metrik evaluasi menyaring `is_observed == True`.
- [ ] **6.2 Verifikasi Build Frontend & Anggaran Ukuran (`frontend/dist/`)**
  - Jalankan `npm --prefix frontend run lint` (`tsc --noEmit`) dan `npm --prefix frontend run build`.
  - Verifikasi ukuran bundel `frontend/dist/` `< 250 KB` dan pastikan `uv run beijing-pm25 web` berhasil menyajikan halaman web + seluruh endpoint `/api/*` tanpa error konsol maupun masalah kontras di ketujuh tema.
- [ ] **6.3 Pembaruan `README.md` & Gerbang Kualitas Akhir (`AGENTS.md` DoD)**
  - Dokumentasikan cara menjalankan web editorial baru (`uv run beijing-pm25 web` serta mode dev Vite) di `README.md` berdampingan dengan perintah CLI dan Streamlit.
  - Jalankan dan luluskan seluruh validasi wajib:
    - `uv run ruff format --check src tests`
    - `uv run ruff check src tests`
    - `uv run ty check src`
    - `uv run pytest` (termasuk tes paket inti, Streamlit lama, dan FastAPI baru)
    - `uv build`
  - Verifikasi `git status` bersih dari artefak sementara (`frontend/node_modules/`, `frontend/dist/`, `dist/`, `.venv/`).
