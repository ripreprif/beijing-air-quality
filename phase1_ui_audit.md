# Phase 1 audit: hero, cards, type hierarchy and copy

Scope: `TASKS.md` lines 138–192, Phase 1 only. **No files were modified.**
Files audited: [app.py](file:///c:/Users/arief/TUGAS%20SEMESTER%205/Machine%20Learning/time-series/src/beijing_pm25/web/app.py), [ui.py](file:///c:/Users/arief/TUGAS%20SEMESTER%205/Machine%20Learning/time-series/src/beijing_pm25/web/ui.py), [home.py](file:///c:/Users/arief/TUGAS%20SEMESTER%205/Machine%20Learning/time-series/src/beijing_pm25/web/pages/home.py), [data_overview.py](file:///c:/Users/arief/TUGAS%20SEMESTER%205/Machine%20Learning/time-series/src/beijing_pm25/web/pages/data_overview.py), [models_benchmark.py](file:///c:/Users/arief/TUGAS%20SEMESTER%205/Machine%20Learning/time-series/src/beijing_pm25/web/pages/models_benchmark.py), [playground.py](file:///c:/Users/arief/TUGAS%20SEMESTER%205/Machine%20Learning/time-series/src/beijing_pm25/web/pages/playground.py), and `MODEL_SPECS` in [state.py](file:///c:/Users/arief/TUGAS%20SEMESTER%205/Machine%20Learning/time-series/src/beijing_pm25/web/state.py#L78-L110).

> [!NOTE]
> **What already passes:** I found 0 emojis in any web module. Icons are Material icons on nav links and buttons, which is fine. There is no `st.info()`, `st.success()` or `st.container(border=True)` anywhere. `st.warning()` and `st.error()` are used only for input validation (`models_benchmark.py:322,330,344`, `playground.py:915,1299`), so they all stay. None of the proposed fixes touch `domain/`, `io/`, `application/`, `charts.py` data logic or `state.py` loaders.

---

## P0: biggest visible problems

### 1.1 Hero and top of each page

| # | [File:Line] | Issue | Proposed replacement |
|---|---|---|---|
| H1 | `home.py:34-48` → `ui.py:2029-2050`, CSS `ui.py:607-715` | **Hero.** A glass gradient banner with 2 decorative radial blobs (`::before`/`::after`), an eyebrow pill with a dot (`CRISP-DM × MLOPS · …`), a 40-word marketing subtitle (*"Platform analitik dan inferensi…"*, *"On-Demand Lazy Loading"*) and 4 pill badges. | Remove the banner, eyebrow and chips. Use plain markup with no wrapper: **Title:** `Prakiraan PM2.5 Per Jam di Beijing`. **Subtitle** (st.caption-scale, 12 words): `Prediksi PM2.5 (µg/m³) satu jam ke depan · data 2010–2014, uji 2014.` Move the alarm stat from the chip into the KPI row (see K1). |
| H2 | `data_overview.py:152-164`, `models_benchmark.py:98-110`, `playground.py:722-735` → `ui.py:2053-2074`, CSS `ui.py:717-750` | **Hero.** Every subpage repeats a mini-hero: glass card, eyebrow pill (`MODUL 0X · …`) and 3 meta chips. The playground chips are instructions dressed as badges (`Langkah 1: …`) and repeat the LANGKAH sections. | Same flat header everywhere: **Data:** `Data & EDA` / `Dataset UCI Beijing PM2.5 (Kedubes AS), per jam, 2 Jan 2010 – 31 Des 2014.` **Model:** `Model & Evaluasi` / `7 model diuji pada 8.661 jam observasi asli tahun 2014.` **Playground:** `Uji Coba Ramal` / `Kejadian nyata 2014, tebak buta, atau simulasi cuaca — ramal 1 jam ke depan.` Drop all `meta_chips`. |
| H3 | `app.py:46-56, 81-89` | **Hero/Copy.** The sidebar brand uses an English eyebrow plus a "Studio" product name, which clashes with the Indonesian UI. The meta block shows developer jargon (`Arsitektur: mlops-industrialization`, `Zero Leakage`). | Brand becomes one line, `PM2.5 Beijing`, plus the caption `Prakiraan per jam · standar US EPA`. Delete the `lg-sidebar-meta` block. The RAM panel stays (see C-table). |

### 1.2 Card bloat: global CSS that boxes everything

| # | [File:Line] | Issue | Proposed replacement |
|---|---|---|---|
| G1 | `ui.py:1419-1432` (`stPlotlyChart`), `1434-1447` (`stDataFrame`), `1449-1461` (`stExpander`) | **Card.** Every chart, table and expander gets a glass card with blur and shadow. Charts inside tabs end up as a box inside a pill tablist. | **Flatten.** Remove the blur and shadow. At most keep a `1px solid rgba(15,23,42,.08)` hairline, `border-radius: .75rem`, transparent background. Chart content is untouched. |
| G2 | `ui.py:537-569` | **Card.** KPI `stMetric` has blur, a 3-layer shadow, `squircle` and a hover lift (`translateY(-2px)`) on non-interactive data. | **Keep** as a KPI card, but standardize it (see T3). Remove the hover transform. |
| G3 | `ui.py:1394-1407` (`stForm`) + callouts inside forms at `playground.py:893-905, 1146-1157` | **Card (nested).** A glass form panel contains `lg-callout` glass cards, so there are cards inside a card. | Keep the form (it's the main control group). Change each inner callout to a single `st.caption` line (copy in X7/X8). |

### 1.4 Copy: the worst offenders

| # | [File:Line] | Issue | Proposed replacement |
|---|---|---|---|
| X1 | `home.py:37-41` | **Copy.** Marketing fluff: *"Platform analitik dan inferensi … 7 arsitektur Machine Learning dan Foundation Model Deep Learning … On-Demand Lazy Loading"*. Naive Persistence is not ML, and lazy loading is infrastructure, not a user benefit. | Replaced by the H1 subtitle. |
| X2 | Repeated "zero leakage" messaging: `home.py:39,95`, `app.py:86`, `data_overview.py:186-187`, `models_benchmark.py:102`, `playground.py:449,456-461,490-497,893-905,1056` | **Copy.** The same anti-leakage claim appears about 12 times. In Mode 2 alone it appears 5 times (chip, brief box, 2 strip tiles, form callout, telemetry). | State it **once per page, where it matters**: the Data page methodology, and one caption in Mode 2. Delete the rest (see X8, C-table rows for the brief and telemetry). |
| X3 | Decimal convention: `home.py:44` `43.800`, `data_overview.py:140` vs `models_benchmark.py:160-168`, `state.py:88` `11.186 µg/m³` | **Copy/Type.** Thousands use `.` (Indonesian), but decimals also use `.`. So `MAE 11.186` reads as *eleven thousand* to an Indonesian reader. | Pick one convention. Recommended: keep `.` for decimals (matches tables and Plotly) and write thousands **without** a separator or with a thin space (`43 800`, `8 661`). Alternative: switch decimals to `,` in prose only. **Decision needed.** |

---

## P1: card classification (Keep / Flatten)

| # | [File:Line] | Element | Verdict | Exact change |
|---|---|---|---|---|
| C1 | `home.py:51-81` | 4 × `st.metric` | **Keep** (KPI) | Content fix in K1. |
| C2 | `home.py:89-120` → `ui.py:2092-2105`, CSS `831-890` | 4 workflow step cards (prose) | **Flatten** | Keep the 4-column grid. Remove the card background, border, shadow and the gradient index tile, leaving a plain `01` number in muted tabular type. Copy is in X4. |
| C3 | `home.py:173-192`, CSS `ui.py:1311-1347` | 3 navigation cards plus `st.page_link` | **Flatten** | This duplicates the sidebar nav. Remove the `lg-nav-card` chrome and kicker (`MODUL 0X · …`), and keep one line of description above each `st.page_link`. Alternatively, delete the section. **Decision needed.** |
| C4 | `ui.py:2149-2156` (`render_air_quality_guide_image`) | Callout under the IQAir image | **Flatten** | It repeats the image caption. Merge it into the `st.image` caption: `Label status di aplikasi ini memakai US EPA 2024; kolom China AQI hanya sebagai konteks lokal. Sumber: IQAir.` |
| C5 | `data_overview.py:190-217`, CSS `ui.py:892+` | Chronological split bar | **Keep** (data visual) | Remove the glass card. Keep the bar and legend, and replace the inline `font-size:.82rem` label with the shared caption style. |
| C6 | `data_overview.py:219-244` | 3 preprocessing step cards | **Flatten** | Same treatment as C2. Optionally move them into `st.expander("Metodologi & Parameter Model")` per TASKS 2.4. **Decision needed.** |
| C7 | `data_overview.py:289-295` | Callout "Panduan Interaksi Grafik" | **Flatten** | It's a chart caption. Use `st.caption("Seret area plot atau gunakan range slider untuk memperbesar periode tertentu.")` |
| C8 | `data_overview.py:307-315` | Callout "Temuan Meteorologi Utama" | **Flatten** | Use plain markdown below the heatmap (copy in X5). |
| C9 | `models_benchmark.py:131-155`, CSS `ui.py:1129-1196` | `lg-spec-card` → 3 nested `lg-spec-pane` + 3 chips | **Flatten (nested)** | Remove the outer card. The 3 panes become borderless columns with a bold label; the pro/con colored left rule is optional. The 3 chips become one `st.caption`: `{family} · {complexity} · Alarm >150: {alarm_acc:.2f}%`. |
| C10 | `models_benchmark.py:314-319` → `ui.py:2159-2170` | Telemetry bar holding `Konteks Episode` prose | **Flatten** | Use `st.caption(f"{start} – {end} · {preset_desc}")`. |
| C11 | `models_benchmark.py:368-372` | Callout "Diagnosis Rezim Otomatis" next to 2 metrics | **Flatten** | Plain `st.markdown` in column `d3`: bold label, then `diag.explanation`, then `Juara RMSE: …`. |
| C12 | `playground.py:787-827`, CSS `ui.py:1614-1684` | 3 mode cards plus a `Mode Aktif` pill under `st.segmented_control` | **Flatten** | The segmented control already shows the active mode, so the cards and pill are redundant. Remove both and show **one** `st.caption` for the selected mode (copy in X6). |
| C13 | `playground.py:384-434` (`_render_scenario_briefing`), CSS `ui.py:1686-1810` | `lg-brief-card` → 2 `lg-brief-box` + 5 `lg-weather-item` tiles (3 levels of nesting) | **Split** | Remove the outer card. **Keep** the 5-tile weather strip (KPI). **Flatten** the 2 brief boxes into 2 bold-lead-in lines: `**Kejadian:** {what_happened}` and `**Yang diuji:** {what_this_tests}`. The `spec.tag` chip becomes plain caption text next to the timeline. |
| C14 | `playground.py:447-503` (`_render_blind_isolation_briefing`) | Same 3-level nesting. 2 of the 5 tiles aren't KPIs (`0 Baris (Buta Total)`, `Terkunci`) | **Split** | Keep 3 tiles (Tanggal, Jam & Hari, Musim). Drop the 2 non-KPI tiles and the chip. Flatten the 2 boxes into one sentence (X8). |
| C15 | `playground.py:591-599, 663-671, 690-715`, CSS `ui.py:1821-1885` | `lg-verdict-card` with an eyebrow pill → 3 nested `lg-verdict-tile` | **Keep tiles, flatten wrapper** | Remove the outer gradient card and the eyebrow pill. The 3 tiles stay as KPI cards using the standard KPI style (T3). The summary becomes one sentence below them (X9). |
| C16 | `ui.py:2185-2245`, CSS `1011-1127` | `lg-epa-result` → 2 nested `lg-epa-advisory-box` | **Keep card, flatten inner boxes** | The result card is primary output. The two advisory boxes become plain labeled paragraphs separated by the existing `<hr>`. |
| C17 | `playground.py:953-980, 1362-1389`, CSS `ui.py:1268-1309, 1907-1934` | Empty state: glass card + SVG icon + 3 nested step cards | **Flatten** | One muted line instead of the card, for example `st.caption("Tekan Jalankan Prediksi untuk melihat hasil.")`. The 3 "what you'll see" step cards are filler; delete them. |
| C18 | `playground.py:1106-1109`, `1407-1414` | Recipe callout; "Catatan Simulasi" callout | **Flatten / Keep-as-alert** | Recipe callout becomes `st.caption(active_recipe.explanation)`. "Catatan Simulasi" is a genuine state warning, so keep it as an alert, shortened to one line: `st.warning("Belum ada parameter cuaca yang diubah — hasil ditampilkan sebagai uji kejadian nyata.")` |
| C19 | `playground.py:1053-1060, 1498-1504` | Telemetry footer | **Flatten** | One `st.caption`: `Waktu proses {ms} ms · Model di RAM: {…}`. |
| C20 | `app.py:58-74` | Sidebar RAM status panel | **Keep** | It's a live interactive status panel. Only align its radius and padding with T3. |

---

## P1: typographic hierarchy (1.3)

| # | [File:Line] | Issue | Proposed replacement |
|---|---|---|---|
| T1 | `ui.py:580-593` vs `766-771` | **Type (inverted scale).** The KPI value `clamp(.96rem…1.24rem)` is *smaller* than section `h2` `clamp(1.12rem…1.36rem)`. The primary number doesn't stand out from its label (`.78rem`). | KPI value `1.5rem / 700 / tabular-nums`, label `.8rem` muted, delta `.75rem`. Section `h2` `1.25rem`, page `h1` `1.75rem`. |
| T2 | `ui.py:2077-2089`, used at `models_benchmark.py:374`, `playground.py:1008,1043,1441,1482` | **Type (flat levels).** Subsections without an eyebrow still render as `h2`, the same level as major sections. "Peringkat Lokal Model Terpilih" sits visually equal to "Tabel Komparasi…". | Add a `level: int = 2` parameter to `render_section_header`. Call these 5 with `level=3` (`h3`, `1.05rem`). |
| T3 | Radius and padding drift: `--lg-radius-panel 1.5rem`, `-card 1.25rem`, `-control .875rem`, plus literals `.7rem` (`ui.py:856`), `1rem` (`1290`), `.35rem` (`888`), and `corner-shape: squircle` | **Card (inconsistent KPI tiles).** There are three KPI tile styles: `stMetric` (pad `.95/1.05`, r `1.25`, shadow-md), `lg-verdict-tile` (pad `.75/.92`, r `.875`, shadow-sm), `lg-weather-item` (pad `.58/.75`, r `.875`). | One KPI token: `padding: .875rem 1rem; border: 1px solid rgba(15,23,42,.08); border-radius: .75rem; background: rgba(255,255,255,.7); box-shadow: none; backdrop-filter: none`. Apply it to all three. Collapse radii to two values: `.75rem` (cards) and `999px` (controls only). |
| T4 | Eyebrows on every section (`ui.py:758-764`; e.g. `home.py:85,124,133,144`, `data_overview.py:185,248,268`, `models_benchmark.py:114,230,276`) | **Type (3-tier stack).** Each section is uppercase eyebrow + h2 + subtitle. Eyebrows like `ARSITEKTUR PIPELINE` or `EKSPLORASI VISUAL` add no information. | Remove all eyebrows **except** `LANGKAH 0X` in the playground, which marks real steps. |
| T5 | Prose width: `.lg-callout-body` (`ui.py:1261`), `.lg-verdict-summary` (`1879`), and every `st.markdown` inside expanders (`models_benchmark.py:159-178`, `playground.py:739-759,1000-1006,1431-1438`) | **Type (line length).** No `max-width`, so lines run up to ~180 characters inside the 1380px container. `.lg-page-header p` is `76ch`. | Scoped rule (Phase 2.3): `.stMarkdown p, .stMarkdown li, .lg-verdict-summary { max-width: 70ch; }`. Set page subtitle to `70ch`. |
| T6 | Card prose at `.86–.87rem` (`ui.py:876,1192,1262,1343,1749`), section subtitle `.88rem` | **Type (body below 1rem).** Explanatory text is smaller than the TASKS target of `1rem / 1.55`. | Once flattened, prose inherits `1rem / 1.55`. Keep `.875rem` only for captions and tile sublabels. |
| T7 | `playground.py:738`, `models_benchmark.py:158,172` | **Type/Copy.** Expander labels are full sentences (up to 95 characters). | `Panduan mode & istilah` · `Mengapa juara berbeda per metrik` · `Ablasi kovariat TimesFM (Validation 2013)` |
| T8 | Section titles naming tools or restating the obvious: `data_overview.py:269` *"…Interaktif (Plotly)"*, `models_benchmark.py:277` *"Grafik Interaktif: …"*, `home.py:86` *"(End-to-End CRISP-DM × MLOps)"* | **Type/Copy.** | `Eksplorasi Visual` · `Aktual vs Prediksi per Jam` · `Alur Kerja` |
| T9 | Tabular numbers | **Type.** `tabular-nums` is already on metrics, telemetry, chips and the EPA value. `st.dataframe` renders to a canvas, so CSS can't reach it, but Styler `.format()` already fixes the decimals. | No action needed beyond T1/T3. |

### K1: home KPI row content (`home.py:51-81`)

The current values mix types: c2's value is a model *name* while c3's is a number, and c1 (`7 Model`) is low-signal. Proposed, same 4 columns, numbers as values:

| Col | Label | Value | Delta (muted) |
|---|---|---|---|
| c1 | `MAE terbaik · Test 2014` | `{best_mae_val:.3f} µg/m³` | `{best_mae_model}` |
| c2 | `RMSE terbaik · Test 2014` | `{best_rmse_val:.3f} µg/m³` | `{best_rmse_model} · R² {best_r2_val:.4f}` |
| c3 | `Akurasi alarm >150 µg/m³` | `{best_alarm_val:.2f}%` | `{best_alarm_model}` |
| c4 | `Jam uji teramati` | `8 661` | `dari 8 760 jam (2014)` |

---

## P2: copy precision (1.4)

| # | [File:Line] | Current issue | Proposed replacement (figures unchanged) |
|---|---|---|---|
| X4 | `home.py:91-118` step-card bodies | 30–45 words each, with jargon (`@st.cache_resource`, "330M parameter … dari Google Research"). | **01 Split kronologis:** Train 2010–2012 · Val 2013 · Test 2014; Val/Test hanya *causal forward-fill*. **02 Fitur:** 19 fitur per jam → 456 lag (jendela 24 jam). **03 Model:** Naive, Ridge, DecisionTree, RandomForest, HistGB, TimesFM v3.0 (Zero-Shot, + Kovariat). **04 Status:** prediksi dipetakan ke 6 kategori US EPA + saran kesehatan. |
| X5 | `data_overview.py:309-314` | One 50-word sentence. | Takeaway: *Angin dan kelembapan paling menentukan PM2.5.* Then **Menurunkan:** `cbwd_NW`, `wind_speed`, `temp_dewp_spread` (korelasi negatif). **Menaikkan:** `DEWP`, `cbwd_SE` (korelasi positif). |
| X6 | `playground.py:797-822` mode descriptions | Hype words: *"100% buta"*, *"1-klik"*. | Caption for the selected mode only. **M1:** `Model membaca 24 jam sensor asli sebelum jam target, lalu meramal 1 jam berikutnya.` **M2:** `Model hanya belajar dari Train 2010–2012 dan menebak jam 2014 tanpa data 2013–2014.` **M3:** `Ubah angin, suhu, kelembapan atau hujan 1 jam lalu dan lihat respons model.` |
| X7 | `playground.py:1148-1155` callout in form (Mode 1) | Restates the mode and cross-sells Mode 2. | `st.caption("Parameter cuaca memakai pembacaan sensor asli 24 jam sebelum jam target.")` |
| X8 | `playground.py:456-468, 895-902` (Mode 2) | Two boxes plus a callout make the same leakage claim. | One caption above the form: `Model hanya menerima tanggal & jam target; fakta 2014 dibuka setelah tebakan selesai. TimesFM tidak tersedia di mode ini karena butuh deret sensor terbaru.` |
| X9 | `playground.py:542-547, 614-621, 683-688` verdict summaries | 3–4 sentences that repeat what the 3 tiles above already show (actual, best model, delta). | Lead with the interpretation only, in one sentence. **M1:** `{best_model} paling dekat — meleset {best_err:.2f} µg/m³ ({err_grade}).` **M2 (large error):** `Tanpa data 2014, model hanya mengikuti pola musiman 2010–2012 dan melewatkan lonjakan hari ini.` **M3:** `Perubahan cuaca ini membuat PM2.5 {direction_word} {delta_sim:+.2f} µg/m³ dalam 1 jam.` The changed-parameter chips stay. |
| X10 | `models_benchmark.py:159-169` expander bullets | Bullets of 35–45 words; *"Juara #1"* is repeated 3×. | Takeaway: *Tidak ada model yang unggul di semua metrik — pilih sesuai tujuan.* **Akurasi umum:** TimesFM + Kovariat — MAE `11.186`, RMSE `20.693`, R² `0.9510`. **Kategori EPA & kecepatan:** HistGB — EPA `80.73%`, `0.086 dtk`. **Alarm >150:** TimesFM Zero-Shot — `96.44%`, F1 `91.14%`. **RMSE terbaik ML lokal:** RandomForest — `20.797`, R² `0.9506`. |
| X11 | `models_benchmark.py:174-178` ablation paragraph | One 60-word block. | Takeaway: *`cov16_ctx512` dipilih karena error Validation 2013 terendah.* **Val MAE / RMSE:** `12.389` / `23.314 µg/m³`. **Kalibrasi:** PICP P10–P90 `79.48%` (target 80%). **Grid:** konteks 160 vs 512 jam × 10 vs 16 kovariat. |
| X12 | `state.py:78-…` `MODEL_SPECS` pros/cons | *"Juara #1 Overall"*, *"super cepat"*. Long `complexity` strings duplicate `how_it_works`. | Remove the "Juara #1" phrasing (the table already highlights winners). Shorten `complexity` to `330 juta parameter · konteks 512 jam`. Text only; `state.py` loader logic stays untouched. |
| X13 | Section subtitles over ~75 characters: `models_benchmark.py:232`, `playground.py:876,1045,1116`, `home.py:126,136-137` | **Copy.** They explain the UI ("Sel bernuansa hijau menandakan…", "Pilih tab model di bawah…"). | Cut each to 1 short clause or delete it. For example `models_benchmark.py:232` → `Hijau = terbaik per kolom.` and `models_benchmark.py:116` → delete. |

---

## Decisions needed before Phase 2

1. **Number format (X3):** should thousands be written without a separator or with a thin space (`8 661`), or should decimals switch to `,`?
2. **Home nav cards (C3):** flatten them to one line plus a link, or delete the section since the sidebar already covers it?
3. **Methodology expander (C6, TASKS 2.4):** move the Data page's 3 preprocessing steps into `st.expander("Metodologi & Parameter Model")`, or keep them inline as a flat list?
4. **Global chart/table frames (G1):** a 1px hairline, or no frame at all?

> [!IMPORTANT]
> TASKS Phase 3 says `streamlit run app.py`, but the real entrypoint is `uv run streamlit run streamlit_app.py`. Phase 2 verification should use the second command. The headless tests in `tests/test_web_app.py` may assert on hero, chip or callout text, so they need checking after the copy changes.
