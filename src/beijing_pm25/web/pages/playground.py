"""Page 4: Uji Coba Ramal (Forecasting Playground) — Rolling 1-Jam, Uji Tebak Buta Murni Train, & Simulasi Cuaca."""

import time
from dataclasses import dataclass
from datetime import date
from html import escape
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from beijing_pm25.web.charts import (
    plot_blind_day_forecast,
    plot_playground_forecast,
    plot_playground_forecast_h6,
)
from beijing_pm25.web.state import (
    ALL_MODELS,
    BLIND_TRAIN_MODELS,
    HORIZON_MODE_H1,
    HORIZON_MODE_H6,
    HORIZON_MODES,
    TIMESFM_COV_MODEL,
    TIMESFM_ZERO_SHOT_MODEL,
    build_playground_window_and_features,
    get_cleaned_dataset_df,
    get_loaded_models,
    get_train_seasonal_profile,
    has_h6_reports,
    predict_blind_train_only_for_day,
    predict_models_on_playground,
    predict_models_on_playground_h6,
)
from beijing_pm25.web.ui import (
    get_epa_badge_info,
    render_epa_result_card,
    render_html_block,
    render_page_header,
    render_section_header,
)

MODE_HISTORICAL = "Uji Kejadian Nyata (Rolling 1-Jam)"
MODE_BLIND_TRAIN = "Uji Tebak Buta (Murni Train 2010–2012)"
MODE_WHATIF = "Simulasi 'Bagaimana Jika?' (Ubah Cuaca)"

INDONESIAN_DAYS: list[str] = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]


@dataclass(frozen=True)
class ScenarioSpec:
    """Plain-language metadata explaining what a historical test case represents and tests."""

    label: str
    timestamp: str
    tag: str
    what_happened: str
    what_this_tests: str


@dataclass(frozen=True)
class WhatIfRecipe:
    """One-click weather modification preset for intuitive What-If experiments."""

    slug: str
    label: str
    explanation: str


@dataclass(frozen=True)
class BlindDatePreset:
    """Quick-jump 2014 date & hour preset for the Pure Blind Train-only mode."""

    slug: str
    label: str
    picked_date: date
    picked_hour: int


SCENARIOS: list[ScenarioSpec] = [
    ScenarioSpec(
        label="Badai Kabut Asap Ekstrem — 25 Feb 2014, 00:00 (Level Berbahaya)",
        timestamp="2014-02-25 00:00:00",
        tag="Uji Puncak Polusi Ekstrem",
        what_happened=(
            "Udara musim dingin di Beijing sangat lembap dan hampir tidak berangin sehingga partikel kabut asap "
            "terperangkap pekat di level Berbahaya (>350 µg/m³)."
        ),
        what_this_tests=(
            "Menguji apakah model berani memprediksi konsentrasi sangat tinggi saat kondisi darurat, atau justru "
            "terlalu konservatif meramal terlalu rendah."
        ),
    ),
    ScenarioSpec(
        label="Akumulasi Kabut Asap Musim Gugur — 10 Okt 2014, 12:00 (Sangat Tidak Sehat)",
        timestamp="2014-10-10 12:00:00",
        tag="Uji Polusi Regional Pekat",
        what_happened=(
            "Kabut asap tebal bertahan hingga siang hari karena udara jenuh uap air dan aliran udara regional membawa "
            "polutan masuk ke pusat kota."
        ),
        what_this_tests=(
            "Menguji ketepatan model mendeteksi alarm bahaya >150 µg/m³ di tengah hari ketika dispersi udara lemah."
        ),
    ),
    ScenarioSpec(
        label="Sapu Bersih Angin Barat Laut — 12 Okt 2014, 06:00 (Udara Kembali Baik)",
        timestamp="2014-10-12 06:00:00",
        tag="Uji Pembersihan Cepat oleh Angin",
        what_happened=(
            "Setelah episode polusi berat, angin kencang dan kering dari Barat Laut (NW) menyapu bersih kabut asap "
            "Beijing hingga udara kembali aman."
        ),
        what_this_tests=(
            "Menguji kecepatan model beradaptasi saat polusi turun tajam — tidak terjebak menebak angka tinggi "
            "seperti jam-jam sebelumnya."
        ),
    ),
    ScenarioSpec(
        label="Kenaikan Cepat Menjelang Malam — 20 Nov 2014, 18:00 (Tidak Sehat)",
        timestamp="2014-11-20 18:00:00",
        tag="Uji Lonjakan Emisi Sore–Malam",
        what_happened=(
            "Menjelang malam, pendinginan permukaan (inversi suhu) dan aktivitas lalu lintas membuat konsentrasi "
            "PM2.5 naik cepat ke zona Tidak Sehat."
        ),
        what_this_tests=(
            "Menguji kepekaan model menangkap perubahan arah tren dari sedang menuju tidak sehat dalam selang 1 jam."
        ),
    ),
    ScenarioSpec(
        label="Awal Penumpukan Sore — 18 Nov 2014, 16:00 (Sensitif)",
        timestamp="2014-11-18 16:00:00",
        tag="Uji Peringatan Dini Kelompok Rentan",
        what_happened=(
            "Kecepatan angin mulai melemah pada sore hari sehingga polutan perlahan terkumpul memasuki zona sensitif "
            "bagi anak-anak, lansia, dan penderita asma."
        ),
        what_this_tests=(
            "Menguji presisi model di area ambang batas antar-kategori EPA (Sedang vs Tidak Sehat bagi Kelompok Sensitif)."
        ),
    ),
    ScenarioSpec(
        label="Siang Cerah Musim Panas — 04 Agu 2014, 15:00 (Sedang)",
        timestamp="2014-08-04 15:00:00",
        tag="Uji Stabilitas Udara Terkendali",
        what_happened=(
            "Cuaca musim panas yang hangat menciptakan sirkulasi udara vertikal yang baik sehingga polusi bertahan "
            "di tingkat rendah hingga sedang."
        ),
        what_this_tests=(
            "Memastikan model tetap stabil dan tidak memicu peringatan palsu (false alarm) saat kondisi udara aman."
        ),
    ),
    ScenarioSpec(
        label="Pilih Tanggal & Jam Sendiri (Tahun Uji 2014)",
        timestamp="CUSTOM",
        tag="Uji Bebas Tahun 2014",
        what_happened="Anda bebas memilih tanggal dan jam mana pun sepanjang tahun uji 2014 untuk diinspeksi.",
        what_this_tests=(
            "Menguji keandalan model di waktu pilihan Anda sendiri menggunakan histori 24 jam sebelum jam target."
        ),
    ),
]

SCENARIOS_BY_LABEL: dict[str, ScenarioSpec] = {s.label: s for s in SCENARIOS}

BLIND_DATE_PRESETS: list[BlindDatePreset] = [
    BlindDatePreset("custom_default", "Pilih Bebas (Default 15 Mar · 12:00)", date(2014, 3, 15), 12),
    BlindDatePreset("feb25", "25 Feb 2014 · 00:00 (Musim Dingin)", date(2014, 2, 25), 0),
    BlindDatePreset("aug04", "04 Agu 2014 · 15:00 (Musim Panas)", date(2014, 8, 4), 15),
    BlindDatePreset("oct10", "10 Okt 2014 · 12:00 (Musim Gugur)", date(2014, 10, 10), 12),
    BlindDatePreset("nov20", "20 Nov 2014 · 18:00 (Malam Transisi)", date(2014, 11, 20), 18),
]

BLIND_PRESETS_BY_LABEL: dict[str, BlindDatePreset] = {p.label: p for p in BLIND_DATE_PRESETS}

WHATIF_RECIPES: list[WhatIfRecipe] = [
    WhatIfRecipe(
        slug="original",
        label="Nilai Asli Sensor",
        explanation="Menggunakan angka cuaca asli 1 jam lalu sebagai titik awal; geser slider di bawah untuk bereksperimen bebas.",
    ),
    WhatIfRecipe(
        slug="nw_gale",
        label="Angin Kencang Barat Laut",
        explanation="Mengubah arah angin ke Barat Laut (NW) dengan kecepatan 15 m/s untuk menguji apakah model memprediksi polusi tersapu turun.",
    ),
    WhatIfRecipe(
        slug="stagnant_fog",
        label="Udara Tenang & Sangat Lembap",
        explanation="Membuat angin nyaris berhenti (0.5 m/s, arah cv) dan titik embun mendekati suhu agar udara jenuh, menguji respons saat kabut asap tertahan.",
    ),
    WhatIfRecipe(
        slug="heavy_rain",
        label="Hujan Beruntun 6 Jam",
        explanation="Mensimulasikan hujan turun 6 jam berturut-turut dengan angin 5 m/s untuk menguji efek pembilasan polutan oleh hujan.",
    ),
    WhatIfRecipe(
        slug="pollution_spike",
        label="Lonjakan Polusi +120 µg/m³",
        explanation="Menaikkan PM2.5 1 jam lalu sebesar +120 µg/m³ untuk menguji seberapa cepat tiap model merespons lonjakan mendadak.",
    ),
]

RECIPES_BY_LABEL: dict[str, WhatIfRecipe] = {r.label: r for r in WHATIF_RECIPES}

WIND_DIR_LABELS: dict[str, str] = {
    "NW": "Barat Laut (NW) — Penyapu polusi",
    "SE": "Tenggara (SE) — Lembap / polutan",
    "NE": "Timur Laut (NE) — Angin timur laut",
    "cv": "Tenang (cv) — Udara diam / stagnan",
}

WIND_DIR_SHORT: dict[str, str] = {
    "NW": "Barat Laut (NW)",
    "SE": "Tenggara (SE)",
    "NE": "Timur Laut (NE)",
    "cv": "Tenang (cv)",
}


def _describe_season(month: int) -> str:
    """Returns Beijing meteorological season name in Indonesian."""
    if month in (12, 1, 2):
        return "Musim Dingin"
    if month in (3, 4, 5):
        return "Musim Semi"
    if month in (6, 7, 8):
        return "Musim Panas"
    return "Musim Gugur"


def _describe_humidity(temp_c: float, dewp_c: float) -> str:
    """Translates TEMP - DEWP spread into plain Indonesian atmospheric humidity."""
    spread = max(0.0, temp_c - dewp_c)
    if spread <= 2.5:
        return f"Sangat lembap (selisih {spread:.1f} °C)"
    if spread <= 7.0:
        return f"Lembap sedang (selisih {spread:.1f} °C)"
    if spread <= 14.0:
        return f"Cukup kering (selisih {spread:.1f} °C)"
    return f"Udara kering (selisih {spread:.1f} °C)"


def _describe_wind_strength(speed_ms: float) -> str:
    """Translates instantaneous wind speed into plain Indonesian."""
    if speed_ms < 1.5:
        return "Hampir diam / stagnan"
    if speed_ms < 5.0:
        return "Sepoi-sepoi"
    if speed_ms < 10.0:
        return "Cukup kencang"
    return "Angin kencang"


def _describe_error_grade(abs_err: float) -> str:
    """Returns a friendly accuracy interpretation for a single-hour absolute error."""
    if abs_err <= 10.0:
        return "Sangat akurat"
    if abs_err <= 25.0:
        return "Akurat"
    if abs_err <= 50.0:
        return "Cukup dekat"
    return "Selisih cukup lebar"


def _resolve_target_timestamp(spec: ScenarioSpec) -> pd.Timestamp:
    """Resolves the target 2014 timestamp from a preset or custom date/hour pickers."""
    if spec.timestamp != "CUSTOM":
        ts = pd.Timestamp(spec.timestamp)
        assert isinstance(ts, pd.Timestamp)
        return ts

    c_date, c_hour = st.columns(2)
    with c_date:
        picked_date = st.date_input(
            "Tanggal Target (2014)",
            value=date(2014, 3, 15),
            min_value=date(2014, 1, 1),
            max_value=date(2014, 12, 31),
        )
    with c_hour:
        picked_hour = st.selectbox(
            "Jam Target yang Ingin Diramal",
            options=[f"{h:02d}:00:00" for h in range(24)],
            index=12,
        )
    d_val = picked_date if isinstance(picked_date, date) else date(2014, 3, 15)
    ts = pd.Timestamp(f"{d_val.strftime('%Y-%m-%d')} {picked_hour}")
    assert isinstance(ts, pd.Timestamp)
    return ts


def _extract_lag1_defaults(clean_df: pd.DataFrame, target_ts: pd.Timestamp) -> dict[str, Any]:
    """Extracts exact historical t-1 sensor readings to pre-populate the Playground."""
    loc = clean_df.index.get_loc(target_ts)
    if not isinstance(loc, int) or loc < 1:
        raise ValueError(f"Timestamp {target_ts} tidak valid.")
    lag1 = clean_df.iloc[loc - 1]
    ohe_cols = ["cbwd_NE", "cbwd_NW", "cbwd_SE", "cbwd_cv"]
    cbwd_code = str(lag1[ohe_cols].idxmax()).removeprefix("cbwd_")
    return {
        "pm25_lag1": round(float(lag1["pm2.5"]), 1),
        "TEMP": round(float(lag1["TEMP"]), 1),
        "DEWP": round(float(lag1["DEWP"]), 1),
        "PRES": round(float(lag1["PRES"]), 1),
        "wind_speed": round(float(lag1["wind_speed"]), 2),
        "cbwd": cbwd_code if cbwd_code in WIND_DIR_LABELS else "NW",
        "Ir": int(round(float(lag1["Ir"]))),
        "Is": int(round(float(lag1["Is"]))),
    }


def _apply_whatif_recipe(defaults: dict[str, Any], recipe_slug: str) -> dict[str, Any]:
    """Returns slider initial values derived from the baseline sensor reading and a chosen What-If recipe."""
    vals = dict(defaults)
    if recipe_slug == "nw_gale":
        vals["cbwd"] = "NW"
        vals["wind_speed"] = 15.0
    elif recipe_slug == "stagnant_fog":
        vals["cbwd"] = "cv"
        vals["wind_speed"] = 0.5
        vals["DEWP"] = round(max(-40.0, min(35.0, float(vals["TEMP"]) - 0.5)), 1)
    elif recipe_slug == "heavy_rain":
        vals["Ir"] = 6
        vals["wind_speed"] = 5.0
    elif recipe_slug == "pollution_spike":
        vals["pm25_lag1"] = round(min(999.0, float(vals["pm25_lag1"]) + 120.0), 1)
    return vals


def _compute_changed_parameters(defaults: dict[str, Any], user_inputs: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Lists human-readable parameter differences between original t-1 readings and What-If inputs."""
    specs = [
        ("pm25_lag1", "PM2.5 1 Jam Lalu", "µg/m³"),
        ("wind_speed", "Kecepatan Angin", "m/s"),
        ("cbwd", "Arah Angin", ""),
        ("TEMP", "Suhu Udara", "°C"),
        ("DEWP", "Titik Embun", "°C"),
        ("PRES", "Tekanan Udara", "hPa"),
        ("Ir", "Lama Hujan", "jam"),
        ("Is", "Lama Salju", "jam"),
    ]
    diffs: list[tuple[str, str, str]] = []
    for key, label, unit in specs:
        old_val = defaults[key]
        new_val = user_inputs[key]
        if isinstance(old_val, (int, float)):
            if abs(float(new_val) - float(old_val)) > 0.05:
                old_str = f"{old_val} {unit}".strip()
                new_str = f"{new_val} {unit}".strip()
                diffs.append((label, old_str, new_str))
        elif str(new_val) != str(old_val):
            diffs.append(
                (
                    label,
                    WIND_DIR_SHORT.get(str(old_val), str(old_val)),
                    WIND_DIR_SHORT.get(str(new_val), str(new_val)),
                )
            )
    return diffs


def _render_scenario_briefing(
    spec: ScenarioSpec,
    target_ts: pd.Timestamp,
    defaults: dict[str, Any],
) -> None:
    """Renders a plain-language Scenario Briefing + 1-hour-prior Weather Snapshot card."""
    ref_ts = target_ts - pd.Timedelta(hours=1)
    pm_badge = get_epa_badge_info(float(defaults["pm25_lag1"]))
    humidity_desc = _describe_humidity(float(defaults["TEMP"]), float(defaults["DEWP"]))
    wind_desc = _describe_wind_strength(float(defaults["wind_speed"]))
    wind_dir = WIND_DIR_SHORT.get(str(defaults["cbwd"]), str(defaults["cbwd"]))

    ir_hrs = int(defaults["Ir"])
    is_hrs = int(defaults["Is"])
    if ir_hrs > 0:
        precip_val = f"Hujan {ir_hrs} jam"
        precip_sub = "Ada efek pembilasan hujan"
    elif is_hrs > 0:
        precip_val = f"Salju {is_hrs} jam"
        precip_sub = "Presipitasi salju aktif"
    else:
        precip_val = "Tidak hujan / salju"
        precip_sub = "0 jam hujan · 0 jam salju"

    render_html_block(
        f"""
        <section class="lg-brief-section">
            <div class="lg-brief-meta">
                {escape(spec.tag)} &middot; Data dibaca s.d. {ref_ts.strftime("%d %b %Y, %H:%M")} &rarr; Meramal {target_ts.strftime("%d %b %Y, %H:%M")}
            </div>
            <div class="lg-brief-notes">
                <p><strong>Kejadian:</strong> {escape(spec.what_happened)}</p>
                <p><strong>Yang diuji:</strong> {escape(spec.what_this_tests)}</p>
            </div>
            <div class="lg-weather-heading">
                Kondisi Sensor Asli 1 Jam Sebelum Target ({ref_ts.strftime("%H:%M")})
            </div>
            <div class="lg-grid-shell">
                <div class="lg-weather-strip">
                    <div class="lg-weather-item">
                        <div class="lg-weather-key">Polusi Awal (PM2.5)</div>
                        <div class="lg-weather-val">{float(defaults["pm25_lag1"]):.1f} µg/m³</div>
                        <div class="lg-weather-sub">{escape(pm_badge.short_label)}</div>
                    </div>
                    <div class="lg-weather-item">
                        <div class="lg-weather-key">Angin</div>
                        <div class="lg-weather-val">{float(defaults["wind_speed"]):.1f} m/s · {escape(wind_dir)}</div>
                        <div class="lg-weather-sub">{escape(wind_desc)}</div>
                    </div>
                    <div class="lg-weather-item">
                        <div class="lg-weather-key">Suhu &amp; Kelembapan</div>
                        <div class="lg-weather-val">{float(defaults["TEMP"]):.1f} °C (Embun {float(defaults["DEWP"]):.1f} °C)</div>
                        <div class="lg-weather-sub">{escape(humidity_desc)}</div>
                    </div>
                    <div class="lg-weather-item">
                        <div class="lg-weather-key">Tekanan Udara</div>
                        <div class="lg-weather-val">{float(defaults["PRES"]):.1f} hPa</div>
                        <div class="lg-weather-sub">Normal permukaan ~1013 hPa</div>
                    </div>
                    <div class="lg-weather-item">
                        <div class="lg-weather-key">Hujan &amp; Salju</div>
                        <div class="lg-weather-val">{escape(precip_val)}</div>
                        <div class="lg-weather-sub">{escape(precip_sub)}</div>
                    </div>
                </div>
            </div>
        </section>
        """
    )


def _render_blind_isolation_briefing(target_ts: pd.Timestamp) -> None:
    """Renders the flattened Pure Train-Only context strip for Mode 2."""
    _, _, train_obs_count = get_train_seasonal_profile()
    day_name = INDONESIAN_DAYS[int(target_ts.day_of_week)]
    season_name = _describe_season(int(target_ts.month))
    train_count_fmt = f"{train_obs_count:,}".replace(",", ".")

    render_html_block(
        f"""
        <section class="lg-brief-section">
            <div class="lg-brief-meta">
                Belajar: Train 2010–2012 ({train_count_fmt} jam) &rarr; Tebak Buta: {day_name}, {target_ts.strftime("%d %b %Y · %H:%M")}
            </div>
            <div class="lg-brief-notes">
                <p>
                    Model hanya menerima informasi kalender target (tanggal, hari, jam, dan musim) tanpa data
                    polusi maupun cuaca tahun 2013–2014; fakta aktual 2014 dibuka setelah tebakan selesai.
                </p>
            </div>
            <div class="lg-grid-shell">
                <div class="lg-weather-strip is-compact">
                    <div class="lg-weather-item">
                        <div class="lg-weather-key">Tanggal Target</div>
                        <div class="lg-weather-val">{target_ts.strftime("%d %b %Y")}</div>
                        <div class="lg-weather-sub">Tahun Uji (Test 2014)</div>
                    </div>
                    <div class="lg-weather-item">
                        <div class="lg-weather-key">Jam &amp; Hari</div>
                        <div class="lg-weather-val">{target_ts.strftime("%H:%M")} · {day_name}</div>
                        <div class="lg-weather-sub">Pola harian &amp; mingguan</div>
                    </div>
                    <div class="lg-weather-item">
                        <div class="lg-weather-key">Musim di Beijing</div>
                        <div class="lg-weather-val">{season_name}</div>
                        <div class="lg-weather-sub">Bulan ke-{int(target_ts.month)}</div>
                    </div>
                </div>
            </div>
        </section>
        """
    )


def _render_result_verdict(result: dict[str, Any]) -> None:
    """Renders an easy-to-understand executive conclusion banner summarizing the experiment outcome."""
    res_ts: pd.Timestamp = result["target_ts"]
    preds_map: dict[str, float] = result["preds_map"]
    actual_val: float = result["actual_val"]
    is_obs: bool = result["is_observed"]
    is_mod: bool = result["is_modified"]
    is_blind: bool = bool(result.get("is_blind", False))
    changed_params: list[tuple[str, str, str]] = result.get("changed_params", [])

    avg_pred = sum(preds_map.values()) / len(preds_map)
    avg_badge = get_epa_badge_info(avg_pred)

    if is_blind:
        seasonal_ref = float(result.get("seasonal_ref", avg_pred))
        day_name = INDONESIAN_DAYS[int(res_ts.day_of_week)]
        if is_obs:
            actual_badge = get_epa_badge_info(actual_val)
            best_model, best_pred = min(preds_map.items(), key=lambda kv: abs(kv[1] - actual_val))
            best_err = abs(best_pred - actual_val)
            err_grade = _describe_error_grade(best_err)

            if best_err <= 35.0:
                insight = (
                    "Kebetulan kondisi udara Beijing pada waktu ini cukup dekat dengan pola musiman normal tahun "
                    "2010–2012, sehingga tebakan buta murni Train sudah mendekati fakta aktual."
                )
            else:
                insight = (
                    "Karena mesin 100% buta terhadap sensor dan cuaca tahun 2014, mesin hanya bisa menebak pola "
                    "musiman rata-rata dari 2010–2012 dan tidak dapat mengetahui adanya lonjakan kabut asap ekstrem "
                    "atau sapuan angin mendadak pada hari ini. Ini memperlihatkan secara nyata mengapa data 24 jam "
                    "terakhir pada Mode 1 sangat drastis menurunkan kesalahan prediksi."
                )

            summary_html = (
                f"Fakta sensor asli pada <strong>{day_name}, {res_ts.strftime('%d %b %Y pukul %H:%M')}</strong> "
                f"adalah <strong>{actual_val:.1f} µg/m³</strong> — kategori <strong>{escape(actual_badge.short_label)}</strong>. "
                f"Dari model tebak buta murni Train (2010–2012), <strong>{escape(best_model)}</strong> paling mendekati "
                f"dengan tebakan <strong>{best_pred:.2f} µg/m³</strong> (selisih <strong>{best_err:.2f} µg/m³</strong> · "
                f"{escape(err_grade).lower()}). {insight}"
            )
            tiles_html = f"""
            <div class="lg-verdict-tile">
                <div class="lg-verdict-tile-label">Fakta Aktual 2014 (Baru Dibuka)</div>
                <div class="lg-verdict-tile-val">{actual_val:.1f} µg/m³</div>
                <div class="lg-verdict-tile-sub">{escape(actual_badge.level_code)} · {escape(actual_badge.short_label)}</div>
            </div>
            <div class="lg-verdict-tile">
                <div class="lg-verdict-tile-label">Tebakan Buta Paling Dekat</div>
                <div class="lg-verdict-tile-val">{escape(best_model)}</div>
                <div class="lg-verdict-tile-sub">Tebakan {best_pred:.2f} µg/m³ · Selisih {best_err:.2f} µg/m³ ({escape(err_grade)})</div>
            </div>
            <div class="lg-verdict-tile">
                <div class="lg-verdict-tile-label">Median Musiman Train (2010–2012)</div>
                <div class="lg-verdict-tile-val">{seasonal_ref:.1f} µg/m³</div>
                <div class="lg-verdict-tile-sub">Pola khas bulan {int(res_ts.month)} pukul {res_ts.strftime("%H:%M")} di Train</div>
            </div>
            """
        else:
            summary_html = (
                f"Sensor asli Beijing sempat tidak merekam pembacaan pada <strong>{res_ts.strftime('%d %b %Y, %H:%M')}</strong>. "
                f"Rata-rata tebakan buta murni Train (2010–2012) adalah <strong>{avg_pred:.2f} µg/m³</strong> "
                f"(kategori <strong>{escape(avg_badge.short_label)}</strong>); lihat kurva 24 jam di bawah untuk "
                "membandingkan dengan jam-jam lain yang teramati pada hari yang sama."
            )
            tiles_html = f"""
            <div class="lg-verdict-tile">
                <div class="lg-verdict-tile-label">Fakta Aktual Jam Target</div>
                <div class="lg-verdict-tile-val">Sensor Kosong</div>
                <div class="lg-verdict-tile-sub">Tidak ada pembacaan asli di jam ini</div>
            </div>
            <div class="lg-verdict-tile">
                <div class="lg-verdict-tile-label">Rata-rata Tebakan Buta</div>
                <div class="lg-verdict-tile-val">{avg_pred:.2f} µg/m³</div>
                <div class="lg-verdict-tile-sub">{escape(avg_badge.level_code)} · {escape(avg_badge.short_label)}</div>
            </div>
            <div class="lg-verdict-tile">
                <div class="lg-verdict-tile-label">Median Musiman Train</div>
                <div class="lg-verdict-tile-val">{seasonal_ref:.1f} µg/m³</div>
                <div class="lg-verdict-tile-sub">Hanya dari Train (2010–2012)</div>
            </div>
            """

        render_html_block(
            f"""
            <section class="lg-verdict-section">
                <div class="lg-verdict-grid">{tiles_html}</div>
                <p class="lg-verdict-summary">{summary_html}</p>
            </section>
            """
        )
        return

    lag1_val: float = result["lag1_val"]

    if not is_mod:
        # Mode 1: Real historical verification against actual sensor ground truth
        if is_obs:
            actual_badge = get_epa_badge_info(actual_val)
            best_model, best_pred = min(preds_map.items(), key=lambda kv: abs(kv[1] - actual_val))
            best_err = abs(best_pred - actual_val)
            err_grade = _describe_error_grade(best_err)
            delta_actual = actual_val - lag1_val
            trend_desc = "naik" if delta_actual > 0.5 else ("turun" if delta_actual < -0.5 else "relatif stabil")

            summary_html = (
                f"Pada jam target <strong>{res_ts.strftime('%d %b %Y, %H:%M')}</strong>, fakta sensor asli mencatat "
                f"<strong>{actual_val:.1f} µg/m³</strong> — kategori <strong>{escape(actual_badge.short_label)}</strong>, "
                f"{trend_desc} <strong>{delta_actual:+.1f} µg/m³</strong> dari 1 jam sebelumnya ({lag1_val:.1f} µg/m³). "
                f"Dari model yang diuji, <strong>{escape(best_model)}</strong> menghasilkan tebakan paling dekat "
                f"sebesar <strong>{best_pred:.2f} µg/m³</strong> dengan selisih hanya <strong>{best_err:.2f} µg/m³</strong> "
                f"({escape(err_grade).lower()})."
            )
            tiles_html = f"""
            <div class="lg-verdict-tile">
                <div class="lg-verdict-tile-label">Fakta Sensor Asli (Target)</div>
                <div class="lg-verdict-tile-val">{actual_val:.1f} µg/m³</div>
                <div class="lg-verdict-tile-sub">{escape(actual_badge.level_code)} · {escape(actual_badge.short_label)}</div>
            </div>
            <div class="lg-verdict-tile">
                <div class="lg-verdict-tile-label">Model Paling Akurat</div>
                <div class="lg-verdict-tile-val">{escape(best_model)}</div>
                <div class="lg-verdict-tile-sub">Tebakan {best_pred:.2f} µg/m³ · Meleset {best_err:.2f} µg/m³ ({escape(err_grade)})</div>
            </div>
            <div class="lg-verdict-tile">
                <div class="lg-verdict-tile-label">Perubahan dari 1 Jam Lalu</div>
                <div class="lg-verdict-tile-val">{delta_actual:+.1f} µg/m³</div>
                <div class="lg-verdict-tile-sub">Dari {lag1_val:.1f} µg/m³ menjadi {actual_val:.1f} µg/m³</div>
            </div>
            """
        else:
            summary_html = (
                f"Sensor asli sempat tidak mencatat angka pada <strong>{res_ts.strftime('%d %b %Y, %H:%M')}</strong>, "
                f"sehingga hanya prediksi model yang ditampilkan (rata-rata <strong>{avg_pred:.2f} µg/m³</strong> · "
                f"{escape(avg_badge.short_label)})."
            )
            tiles_html = f"""
            <div class="lg-verdict-tile">
                <div class="lg-verdict-tile-label">Rata-rata Prediksi Model</div>
                <div class="lg-verdict-tile-val">{avg_pred:.2f} µg/m³</div>
                <div class="lg-verdict-tile-sub">{escape(avg_badge.level_code)} · {escape(avg_badge.short_label)}</div>
            </div>
            <div class="lg-verdict-tile">
                <div class="lg-verdict-tile-label">Status Sensor Asli</div>
                <div class="lg-verdict-tile-val">Tidak Teramati</div>
                <div class="lg-verdict-tile-sub">Celah sensor asli pada jam ini</div>
            </div>
            <div class="lg-verdict-tile">
                <div class="lg-verdict-tile-label">Kondisi 1 Jam Lalu</div>
                <div class="lg-verdict-tile-val">{lag1_val:.1f} µg/m³</div>
                <div class="lg-verdict-tile-sub">Referensi masukan model</div>
            </div>
            """

        render_html_block(
            f"""
            <section class="lg-verdict-section">
                <div class="lg-verdict-grid">{tiles_html}</div>
                <p class="lg-verdict-summary">{summary_html}</p>
            </section>
            """
        )
        return

    # Mode 3: What-If Weather Simulation
    delta_sim = avg_pred - lag1_val
    direction_word = "meningkat" if delta_sim > 0.5 else ("menurun" if delta_sim < -0.5 else "bertahan stabil")
    diff_chips = "".join(
        f'<span class="lg-diff-chip">{escape(label)}: {escape(old_v)} &rarr; {escape(new_v)}</span>'
        for label, old_v, new_v in changed_params
    )
    diff_block = f'<div class="lg-diff-row">{diff_chips}</div>' if diff_chips else ""

    summary_html = (
        f"Dengan kondisi cuaca buatan yang Anda atur pada 1 jam sebelumnya (PM2.5 awal <strong>{lag1_val:.1f} µg/m³</strong>), "
        f"model memprediksi polusi 1 jam kemudian akan <strong>{direction_word}</strong> menjadi rata-rata "
        f"<strong>{avg_pred:.2f} µg/m³</strong> — kategori <strong>{escape(avg_badge.short_label)}</strong> — atau berubah "
        f"<strong>{delta_sim:+.2f} µg/m³</strong>. Karena ini skenario buatan, angka sensor asli tidak dijadikan patokan benar/salah."
    )

    render_html_block(
        f"""
        <section class="lg-verdict-section">
            <div class="lg-verdict-grid">
                <div class="lg-verdict-tile">
                    <div class="lg-verdict-tile-label">PM2.5 Awal Simulasi (1 Jam Lalu)</div>
                    <div class="lg-verdict-tile-val">{lag1_val:.1f} µg/m³</div>
                    <div class="lg-verdict-tile-sub">{escape(get_epa_badge_info(lag1_val).short_label)}</div>
                </div>
                <div class="lg-verdict-tile">
                    <div class="lg-verdict-tile-label">Rata-rata Ramalan Model</div>
                    <div class="lg-verdict-tile-val">{avg_pred:.2f} µg/m³</div>
                    <div class="lg-verdict-tile-sub">{escape(avg_badge.level_code)} · {escape(avg_badge.short_label)}</div>
                </div>
                <div class="lg-verdict-tile">
                    <div class="lg-verdict-tile-label">Dampak Perubahan Cuaca</div>
                    <div class="lg-verdict-tile-val">{delta_sim:+.2f} µg/m³</div>
                    <div class="lg-verdict-tile-sub">Perubahan dalam 1 jam ke depan</div>
                </div>
            </div>
            <p class="lg-verdict-summary">{summary_html}</p>
            {diff_block}
        </section>
        """
    )


def _render_result_verdict_h6(result: dict[str, Any]) -> None:
    """Renders an executive summary banner for 6-hour-ahead (H+1..H+6) trajectory predictions."""
    res_ts: pd.Timestamp = result["target_ts"]
    preds_map_h6: dict[str, list[float]] = result["preds_map_h6"]
    actual_vals_h6: list[float] = result["actual_vals_h6"]
    obs_flags_h6: list[bool] = result["observed_flags_h6"]
    lag1_val: float = result["lag1_val"]
    is_mod: bool = result["is_modified"]
    changed_params: list[tuple[str, str, str]] = result.get("changed_params", [])

    end_ts = res_ts + pd.Timedelta(hours=5)
    peak_model, peak_seq = max(preds_map_h6.items(), key=lambda kv: max(kv[1]))
    peak_val = float(max(peak_seq))
    peak_badge = get_epa_badge_info(peak_val)

    if not is_mod and any(obs_flags_h6):
        obs_actuals = [v for v, ok in zip(actual_vals_h6, obs_flags_h6, strict=False) if ok]
        actual_peak = float(max(obs_actuals))
        actual_peak_badge = get_epa_badge_info(actual_peak)

        def _mae6(seq: list[float]) -> float:
            errs = [abs(p - a) for p, a, ok in zip(seq, actual_vals_h6, obs_flags_h6, strict=False) if ok]
            return float(np.mean(errs)) if errs else float("inf")

        best_model, best_seq = min(preds_map_h6.items(), key=lambda kv: _mae6(kv[1]))
        best_mae6 = _mae6(best_seq)
        summary_html = (
            f"Pada rentang 6 jam <strong>{res_ts.strftime('%d %b %Y %H:%M')} s.d. {end_ts.strftime('%H:%M')}</strong>, "
            f"puncak aktual sensor mencapai <strong>{actual_peak:.1f} µg/m³</strong> "
            f"(<strong>{escape(actual_peak_badge.short_label)}</strong>). Dari model yang dipilih, "
            f"<strong>{escape(best_model)}</strong> mencatat rata-rata error 6-jam terendah sebesar "
            f"<strong>{best_mae6:.2f} µg/m³</strong>."
        )
        tiles_html = f"""
        <div class="lg-verdict-tile">
            <div class="lg-verdict-tile-label">Puncak Aktual (t s.d. t+5)</div>
            <div class="lg-verdict-tile-val">{actual_peak:.1f} µg/m³</div>
            <div class="lg-verdict-tile-sub">{escape(actual_peak_badge.level_code)} · {escape(actual_peak_badge.short_label)}</div>
        </div>
        <div class="lg-verdict-tile">
            <div class="lg-verdict-tile-label">Model Terbaik (MAE 6 Jam)</div>
            <div class="lg-verdict-tile-val">{escape(best_model)}</div>
            <div class="lg-verdict-tile-sub">MAE 6 jam: {best_mae6:.2f} µg/m³ · H+6: {best_seq[-1]:.1f} µg/m³</div>
        </div>
        <div class="lg-verdict-tile">
            <div class="lg-verdict-tile-label">Puncak Ramalan 6 Jam</div>
            <div class="lg-verdict-tile-val">{peak_val:.1f} µg/m³</div>
            <div class="lg-verdict-tile-sub">{escape(peak_model)} · {escape(peak_badge.short_label)}</div>
        </div>
        """
        diff_block = ""
    else:
        avg_h6 = float(np.mean([seq[-1] for seq in preds_map_h6.values()]))
        delta_6h = avg_h6 - lag1_val
        diff_chips = "".join(
            f'<span class="lg-diff-chip">{escape(label)}: {escape(old_v)} &rarr; {escape(new_v)}</span>'
            for label, old_v, new_v in changed_params
        )
        diff_block = f'<div class="lg-diff-row">{diff_chips}</div>' if diff_chips else ""
        summary_html = (
            f"Berdasarkan kondisi awal 1 jam lalu (<strong>{lag1_val:.1f} µg/m³</strong>), lintasan ramalan 6 jam "
            f"(<strong>{res_ts.strftime('%H:%M')}–{end_ts.strftime('%H:%M')}</strong>) diproyeksikan mencapai puncak "
            f"<strong>{peak_val:.1f} µg/m³</strong> (<strong>{escape(peak_badge.short_label)}</strong>) dan rata-rata "
            f"<strong>{avg_h6:.1f} µg/m³</strong> pada jam ke-6 (<strong>{delta_6h:+.1f} µg/m³</strong>)."
        )
        tiles_html = f"""
        <div class="lg-verdict-tile">
            <div class="lg-verdict-tile-label">PM2.5 Awal (1 Jam Lalu)</div>
            <div class="lg-verdict-tile-val">{lag1_val:.1f} µg/m³</div>
            <div class="lg-verdict-tile-sub">{escape(get_epa_badge_info(lag1_val).short_label)}</div>
        </div>
        <div class="lg-verdict-tile">
            <div class="lg-verdict-tile-label">Puncak Proyeksi 6 Jam</div>
            <div class="lg-verdict-tile-val">{peak_val:.1f} µg/m³</div>
            <div class="lg-verdict-tile-sub">{escape(peak_badge.level_code)} · {escape(peak_badge.short_label)}</div>
        </div>
        <div class="lg-verdict-tile">
            <div class="lg-verdict-tile-label">Rata-rata Proyeksi H+6</div>
            <div class="lg-verdict-tile-val">{avg_h6:.1f} µg/m³</div>
            <div class="lg-verdict-tile-sub">Perubahan 6 jam: {delta_6h:+.1f} µg/m³</div>
        </div>
        """

    render_html_block(
        f"""
        <section class="lg-verdict-section">
            <div class="lg-verdict-grid">{tiles_html}</div>
            <p class="lg-verdict-summary">{summary_html}</p>
            {diff_block}
        </section>
        """
    )


def render_playground_page() -> None:
    """Renders the guided, user-friendly 3-mode Forecasting Playground page."""
    clean_df = get_cleaned_dataset_df()

    render_page_header(
        title="Uji Coba Ramal",
        subtitle="Kejadian nyata 2014, tebak buta, atau simulasi cuaca — ramal 1 jam (t) atau 6 jam (t s.d. t+5).",
    )

    # Collapsible Plain-Language Glossary for First-Time Users
    with st.expander("Baru pertama kali mencoba? Baca penjelasan singkat perbedaan 3 mode & arti istilah di sini"):
        st.markdown(
            "**Apa beda Mode 1 (Rolling 1-Jam) dan Mode 2 (Tebak Buta Murni Train)?**\n"
            "- Pada **Mode 1 (Rolling 1-Jam)**, model dilatih pada `Train (2010–2012)` lalu diberi pembacaan sensor "
            "24 jam terakhir hingga 1 jam sebelumnya (`t-1`) untuk meramal 1 jam berikutnya (`t`) — seperti sistem "
            "peringatan dini *real-time* yang terhubung ke sensor aktif.\n"
            "- Pada **Mode 2 (Tebak Buta Murni Train)**, mesin **100% dilarang melihat satu pun baris data Test 2014** "
            "(maupun Validation 2013). Mesin hanya belajar pola musiman & jam harian dari `Train (2010–2012)`, lalu "
            "menebak tanggal dan jam 2014 pilihan Anda secara buta sebelum fakta aktual dibuka.\n"
            "- Pada **Mode 3 (Simulasi 'Bagaimana Jika?')**, Anda bebas memodifikasi angin, suhu, kelembapan, hujan, "
            "atau polusi 1 jam lalu untuk menguji reaksi model.\n\n"
            "**Arti singkat istilah cuaca & prediksi:**\n"
            "- **PM2.5 (`µg/m³`)**: Kadar debu halus berbahaya di udara (`>150` mulai memicu alarm tidak sehat, "
            "`>225.4` kategori Berbahaya).\n"
            "- **Arah & Kecepatan Angin (`cbwd`)**: Angin **Barat Laut (`NW`)** kering & menyapu polusi; angin "
            "**Tenggara (`SE`)** cenderung lembap/membawa polutan; kondisi **Tenang (`cv`)** membuat asap terperangkap.\n"
            "- **Suhu (`TEMP`) vs Titik Embun (`DEWP`)**: Semakin dekat suhu udara dengan titik embun, udara makin "
            "lembap/jenuh sehingga kabut asap lebih mudah menebal.\n"
            "- **Tekanan Udara (`PRES`)**: Normal di sekitar `1013 hPa`. Tekanan tinggi musim dingin sering menahan "
            "polusi dekat permukaan tanah.\n"
            "- **Rentang `P10–P90` (TimesFM)**: Kisaran keyakinan 80% milik model Foundation TimesFM v3.0."
        )

    # Step 1: Clear 3-Mode Selection (visible segmented control)
    render_section_header(
        eyebrow="LANGKAH 01",
        title="Pilih Jenis Uji Coba yang Ingin Dilakukan",
        subtitle="Bandingkan hasil uji rolling 1-jam, tebak buta murni Train tanpa akses Test, atau simulasi cuaca buatan.",
    )
    selected_mode = st.segmented_control(
        "Jenis Uji Coba",
        options=[MODE_HISTORICAL, MODE_BLIND_TRAIN, MODE_WHATIF],
        default=MODE_HISTORICAL,
        required=True,
        label_visibility="collapsed",
        width="stretch",
        key="playground_mode_selector",
    )
    is_blind_mode = selected_mode == MODE_BLIND_TRAIN
    is_whatif_mode = selected_mode == MODE_WHATIF

    mode_captions = {
        MODE_HISTORICAL: "Model membaca 24 jam sensor asli sebelum jam target, lalu meramal 1 jam berikutnya.",
        MODE_BLIND_TRAIN: "Model hanya belajar dari Train 2010–2012 dan menebak jam 2014 tanpa data 2013–2014.",
        MODE_WHATIF: "Ubah angin, suhu, kelembapan, atau hujan 1 jam lalu dan lihat respons model.",
    }
    st.caption(mode_captions.get(str(selected_mode), mode_captions[MODE_HISTORICAL]))

    # =========================================================================
    # BRANCH A: MODE 2 — PURE BLIND TRAIN-ONLY TEST (ZERO 2014 INPUT TO MODELS)
    # =========================================================================
    if is_blind_mode:
        render_section_header(
            eyebrow="LANGKAH 02",
            title="Pilih Tanggal & Jam di Tahun Uji 2014 yang Ingin Ditebak Secara Buta",
            subtitle="Anda bebas memilih tanggal dan jam mana pun sepanjang 2014, atau klik salah satu tanggal cepat di bawah.",
        )
        quick_pick_label = st.pills(
            "Tanggal Cepat 2014 (Opsional)",
            options=[p.label for p in BLIND_DATE_PRESETS],
            default=BLIND_DATE_PRESETS[0].label,
            label_visibility="collapsed",
            key="pg_blind_preset_pill",
        )
        active_preset = BLIND_PRESETS_BY_LABEL.get(str(quick_pick_label), BLIND_DATE_PRESETS[0])

        b_col1, b_col2 = st.columns(2)
        with b_col1:
            blind_date = st.date_input(
                "Pilih Tanggal Target (Tahun Uji 2014)",
                value=active_preset.picked_date,
                min_value=date(2014, 1, 1),
                max_value=date(2014, 12, 31),
                key=f"pg_blind_date_{active_preset.slug}",
                help="Pilih tanggal mana pun antara 1 Januari 2014 sampai 31 Desember 2014.",
            )
        with b_col2:
            blind_hour_str = st.selectbox(
                "Pilih Jam Target (00:00 – 23:00)",
                options=[f"{h:02d}:00:00" for h in range(24)],
                index=active_preset.picked_hour,
                key=f"pg_blind_hour_{active_preset.slug}",
                help="Pilih jam spesifik pada tanggal tersebut yang akan ditebak mesin secara buta.",
            )

        d_val = blind_date if isinstance(blind_date, date) else active_preset.picked_date
        target_ts = pd.Timestamp(f"{d_val.strftime('%Y-%m-%d')} {blind_hour_str}")
        assert isinstance(target_ts, pd.Timestamp)
        ts_key = target_ts.strftime("%Y%m%d%H")

        _render_blind_isolation_briefing(target_ts)

        render_section_header(
            eyebrow="LANGKAH 03",
            title="Pilih Model Murni Train (2010–2012) & Jalankan Tebakan Buta",
            subtitle="Setiap model di bawah dilatih ulang secara terisolasi hanya pada Train (2010–2012) dan di-cache di RAM saat dipilih.",
        )
        with st.form(key="forecasting_playground_form"):
            selected_blind_models = st.multiselect(
                "Model Murni Train yang Akan Diadu (0% Data Test)",
                options=BLIND_TRAIN_MODELS,
                default=[
                    "HistGradientBoosting (Train Only)",
                    "RandomForest (Train Only)",
                    "Ridge (Train Only)",
                    "Seasonal Baseline (Train 2010–2012)",
                ],
                help=(
                    "Seluruh model ini dilatih 100% hanya pada data observasi Train (2010–2012) menggunakan fitur "
                    "kalender murni (jam, hari, bulan, siklus tahunan) tanpa menyentuh 1 baris pun data 2013–2014."
                ),
            )
            st.caption(
                "Model hanya menerima tanggal dan jam target; fakta 2014 dibuka setelah tebakan selesai. "
                "TimesFM tidak tersedia di mode ini karena membutuhkan deret sensor terbaru."
            )
            submitted_blind = st.form_submit_button(
                "Jalankan Tebakan Buta & Buka Fakta Aktual 2014",
                icon=":material/play_arrow:",
                type="primary",
                width="stretch",
            )

        if submitted_blind:
            if not selected_blind_models:
                st.warning("Silakan pilih minimal 1 model murni Train terlebih dahulu.")
                return
            t_start = time.perf_counter()
            preds_map, day_df, meta = predict_blind_train_only_for_day(
                selected_models=selected_blind_models,
                target_ts=target_ts,
            )
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            st.session_state["playground_last_result"] = {
                "mode": selected_mode,
                "scenario_ts": ts_key,
                "target_ts": target_ts,
                "preds_map": preds_map,
                "day_df": day_df,
                "selected_models": list(selected_blind_models),
                "actual_val": float(meta["actual_val"]),
                "is_observed": bool(meta["is_observed"]),
                "seasonal_ref": float(meta["seasonal_ref"]),
                "train_obs_count": int(meta["train_obs_count"]),
                "is_modified": False,
                "is_blind": True,
                "elapsed_ms": elapsed_ms,
            }

        result = st.session_state.get("playground_last_result")
        is_stale_context = result is not None and (
            result.get("mode") != selected_mode or result.get("scenario_ts") != ts_key
        )
        if result is None or is_stale_context:
            st.caption(
                "Tanggal atau mode baru dipilih — tekan tombol di atas untuk menjalankan tebakan buta."
                if is_stale_context
                else "Fakta aktual 2014 masih terkunci — tekan tombol di atas untuk melihat tebakan buta dan perbandingannya."
            )
            return

        res_ts: pd.Timestamp = result["target_ts"]
        preds_map: dict[str, float] = result["preds_map"]
        day_df: pd.DataFrame = result["day_df"]
        sel_models: list[str] = result["selected_models"]
        actual_val: float = result["actual_val"]
        is_obs: bool = result["is_observed"]

        render_section_header(
            eyebrow="LANGKAH 04 · HASIL TEBAKAN BUTA VS FAKTA AKTUAL",
            title=f"Hasil Uji Tebak Buta — {res_ts.strftime('%d %b %Y, %H:%M')}",
        )
        _render_result_verdict(result)

        fig_blind = plot_blind_day_forecast(day_df=day_df, target_ts=res_ts, selected_models=sel_models)
        st.plotly_chart(fig_blind, width="stretch", theme=None)

        with st.expander("Cara membaca grafik tebakan buta 24 jam di atas"):
            st.markdown(
                "- **Area vertikal berwarna teal lembut**: Menandai tepat **jam target** yang Anda pilih.\n"
                "- **Garis hitam solid + bintang bertepi emas**: Fakta sensor aktual 2014 sepanjang hari itu "
                "(00:00–23:00), yang baru dibuka setelah model selesai menebak.\n"
                "- **Garis berwarna + titik belah ketupat**: Kurva tebakan buta masing-masing model yang hanya "
                "belajar dari pola historis **Train (2010–2012)** tanpa melihat data 2014 sama sekali."
            )

        render_section_header(
            title="Rincian Tebakan Buta Per Model & Status US EPA",
            subtitle="Setiap kartu membandingkan tebakan buta model (murni Train) terhadap fakta aktual jam target.",
            level=3,
        )
        items = list(preds_map.items())
        ref_actual = actual_val if is_obs else None
        if len(items) == 1:
            m_name, p_val = items[0]
            render_epa_result_card(m_name, p_val, lag1_val=None, actual_val=ref_actual)
        else:
            cols = st.columns(2)
            for idx, (m_name, p_val) in enumerate(items):
                with cols[idx % 2]:
                    render_epa_result_card(m_name, p_val, lag1_val=None, actual_val=ref_actual)

        # Summary Table with both exact-hour error and 24-hour daily blind MAE
        obs_day_mask = day_df["is_observed"].astype(bool).to_numpy()
        y_day_true = day_df["y_true_ugm3"].to_numpy(dtype=float)
        summary_rows = []
        for m_name, p_val in items:
            badge = get_epa_badge_info(p_val)
            row_dict: dict[str, Any] = {
                "Model (Murni Train)": m_name,
                "Tebakan Target (µg/m³)": round(p_val, 2),
                "Status US EPA": f"{badge.level_code} · {badge.short_label}",
            }
            if is_obs:
                row_dict["Fakta Aktual"] = round(actual_val, 1)
                row_dict["Error Jam Target"] = round(abs(p_val - actual_val), 2)
            col_pred = f"pred_{m_name}"
            if col_pred in day_df.columns and int(obs_day_mask.sum()) > 0:
                day_mae = float(np.mean(np.abs(y_day_true[obs_day_mask] - day_df[col_pred].to_numpy()[obs_day_mask])))
                row_dict["MAE Seharian (24j)"] = round(day_mae, 2)
            summary_rows.append(row_dict)

        render_section_header(
            title="Tabel Ringkasan Tebakan Buta vs Fakta Aktual 2014",
            subtitle="Diurutkan dari error jam target terkecil; kolom MAE Seharian menunjukkan rata-rata error sepanjang 24 jam tanggal terpilih.",
            level=3,
        )
        sum_df = pd.DataFrame(summary_rows)
        if "Error Jam Target" in sum_df.columns and len(sum_df) > 1:
            sum_df = sum_df.sort_values("Error Jam Target", ascending=True)
        st.dataframe(sum_df, width="stretch", hide_index=True)

        active_models_str = ", ".join(sorted(get_loaded_models())) or "Tidak ada"
        st.caption(f"Waktu proses {result['elapsed_ms']:.1f} ms · Model di RAM: {active_models_str}")
        return

    # =========================================================================
    # BRANCH B: MODE 1 (ROLLING 1-JAM) & MODE 3 (SIMULASI WHAT-IF CUACA)
    # =========================================================================
    render_section_header(
        eyebrow="LANGKAH 02",
        title="Pilih Skenario Kejadian di Beijing (2014)",
        subtitle=(
            "Setiap skenario menguji tantangan yang berbeda — mulai dari badai kabut asap ekstrem hingga sapuan angin bersih."
            if not is_whatif_mode
            else "Pilih satu kejadian nyata sebagai kondisi awal (baseline) sebelum Anda memodifikasi cuacanya."
        ),
    )
    scenario_label = st.selectbox(
        "Pilih Skenario Kejadian",
        options=[s.label for s in SCENARIOS],
        index=0,
    )
    scenario_spec = SCENARIOS_BY_LABEL[scenario_label]
    target_ts = _resolve_target_timestamp(scenario_spec)
    defaults = _extract_lag1_defaults(clean_df, target_ts)
    ts_key = target_ts.strftime("%Y%m%d%H")

    _render_scenario_briefing(scenario_spec, target_ts, defaults)

    # Optional 1-Click What-If Experiment Recipes (shown ONLY in What-If mode)
    active_recipe = WHATIF_RECIPES[0]
    prefill = dict(defaults)
    if is_whatif_mode:
        render_section_header(
            title="Coba Perubahan Cuaca 1-Klik atau Atur Manual di Bawah",
            subtitle="Klik salah satu resep untuk langsung mengisi slider di bawah secara otomatis, lalu sesuaikan seperlunya.",
            level=3,
        )
        chosen_recipe_label = st.pills(
            "Resep Eksperimen Cuaca",
            options=[r.label for r in WHATIF_RECIPES],
            default=WHATIF_RECIPES[0].label,
            label_visibility="collapsed",
            key=f"pg_recipe_{ts_key}",
        )
        if chosen_recipe_label in RECIPES_BY_LABEL:
            active_recipe = RECIPES_BY_LABEL[chosen_recipe_label]
        prefill = _apply_whatif_recipe(defaults, active_recipe.slug)
        st.caption(f"{active_recipe.label}: {active_recipe.explanation}")

    # Step 3: Explicit Form
    render_section_header(
        eyebrow="LANGKAH 03",
        title="Pilih Horizon, Model AI & Jalankan Prediksi"
        if not is_whatif_mode
        else "Atur Horizon, Model & Parameter Simulasi Cuaca",
        subtitle=(
            f"Pilih mode horizon 1 Jam atau 6 Jam serta 1 hingga {len(ALL_MODELS)} model. Hanya model yang Anda pilih yang dimuat ke RAM."
            if not is_whatif_mode
            else "Geser parameter yang ingin Anda ubah (nilai asli sensor ditampilkan sebagai pembanding di bawah tiap kontrol)."
        ),
    )

    h6_ready = has_h6_reports()
    if h6_ready:
        horizon_mode = st.segmented_control(
            "Mode Horizon Ramalan",
            options=HORIZON_MODES,
            default=HORIZON_MODE_H1,
            required=True,
            key="playground_horizon_mode",
        )
    else:
        horizon_mode = HORIZON_MODE_H1
    is_h6_mode = horizon_mode == HORIZON_MODE_H6 and h6_ready

    recipe_key_suffix = f"{ts_key}_{active_recipe.slug}"
    with st.form(key="forecasting_playground_form"):
        selected_models = st.multiselect(
            "Pilih Model AI yang Ingin Diuji (Bisa Lebih dari Satu)",
            options=ALL_MODELS,
            default=[TIMESFM_COV_MODEL, "HistGradientBoosting", TIMESFM_ZERO_SHOT_MODEL],
            help=(
                "Rekomendasi awal: TimesFM v3.0 (+ Kovariat) (juara #1 MAE & RMSE dengan 16 kovariat), "
                "HistGradientBoosting (juara #1 6-Kelas EPA & super cepat), dan TimesFM v3.0 (Zero-Shot) "
                "(juara #1 alarm bahaya >150 µg/m³)."
            ),
        )

        pm25_lag1 = float(defaults["pm25_lag1"])
        wind_val = float(defaults["wind_speed"])
        cbwd_val = str(defaults["cbwd"])
        temp_val = float(defaults["TEMP"])
        dewp_val = float(defaults["DEWP"])
        pres_val = float(defaults["PRES"])
        ir_val = int(defaults["Ir"])
        is_val = int(defaults["Is"])
        use_live_tfm = False

        if not is_whatif_mode:
            st.caption("Parameter cuaca memakai pembacaan sensor asli 24 jam sebelum jam target.")
            submit_label = "Jalankan Prediksi & Bandingkan dengan Fakta"
        else:
            render_html_block('<div class="lg-form-group-title">A. Polusi Awal &amp; Kondisi Angin (1 Jam Lalu)</div>')
            w1, w2, w3 = st.columns([1.15, 1.0, 1.35])
            with w1:
                pm25_lag1 = st.slider(
                    "Kadar PM2.5 1 Jam Lalu (µg/m³)",
                    min_value=0.0,
                    max_value=999.0,
                    value=float(prefill["pm25_lag1"]),
                    step=1.0,
                    key=f"pg_pm25_{recipe_key_suffix}",
                    help="Konsentrasi polusi terakhir sebelum jam target. Faktor paling kuat untuk prediksi 1 jam ke depan.",
                )
                render_html_block(
                    f'<div class="lg-field-hint">Nilai asli sensor: <strong>{float(defaults["pm25_lag1"]):.1f} µg/m³</strong></div>'
                )
            with w2:
                wind_val = st.slider(
                    "Kecepatan Angin (m/s)",
                    min_value=0.0,
                    max_value=35.0,
                    value=min(35.0, max(0.0, float(prefill["wind_speed"]))),
                    step=0.25,
                    key=f"pg_ws_{recipe_key_suffix}",
                    help="Angin <1.5 m/s berarti udara nyaris diam; >8 m/s membantu menyapu polusi keluar kota.",
                )
                render_html_block(
                    f'<div class="lg-field-hint">Nilai asli sensor: <strong>{float(defaults["wind_speed"]):.2f} m/s</strong></div>'
                )
            with w3:
                cbwd_codes = list(WIND_DIR_LABELS.keys())
                cbwd_val = st.selectbox(
                    "Arah Mata Angin",
                    options=cbwd_codes,
                    index=cbwd_codes.index(str(prefill["cbwd"])),
                    format_func=lambda k: WIND_DIR_LABELS[k],
                    key=f"pg_cbwd_{recipe_key_suffix}",
                    help="Barat Laut (NW) umumnya membersihkan polusi; Tenggara (SE) dan Tenang (cv) memicu penumpukan.",
                )
                render_html_block(
                    f'<div class="lg-field-hint">Asli sensor: <strong>{escape(WIND_DIR_SHORT[str(defaults["cbwd"])])}</strong></div>'
                )

            render_html_block(
                '<div class="lg-form-group-title">B. Suhu, Kelembapan, Tekanan Udara &amp; Hujan (1 Jam Lalu)</div>'
            )
            r1_c1, r1_c2, r1_c3 = st.columns(3)
            with r1_c1:
                temp_val = st.slider(
                    "Suhu Udara (°C)",
                    min_value=-25.0,
                    max_value=45.0,
                    value=float(prefill["TEMP"]),
                    step=0.5,
                    key=f"pg_temp_{recipe_key_suffix}",
                    help="Suhu udara permukaan 1 jam sebelum target.",
                )
                render_html_block(
                    f'<div class="lg-field-hint">Asli: <strong>{float(defaults["TEMP"]):.1f} °C</strong></div>'
                )
            with r1_c2:
                dewp_val = st.slider(
                    "Titik Embun / Kelembapan (°C)",
                    min_value=-40.0,
                    max_value=35.0,
                    value=float(prefill["DEWP"]),
                    step=0.5,
                    key=f"pg_dewp_{recipe_key_suffix}",
                    help="Makin dekat ke suhu udara berarti udara makin lembap/jenuh dan kabut asap mudah terbentuk.",
                )
                render_html_block(
                    f'<div class="lg-field-hint">Asli: <strong>{float(defaults["DEWP"]):.1f} °C</strong> (otomatis dibatasi &le; suhu)</div>'
                )
            with r1_c3:
                pres_val = st.slider(
                    "Tekanan Udara (hPa)",
                    min_value=990.0,
                    max_value=1050.0,
                    value=float(prefill["PRES"]),
                    step=0.5,
                    key=f"pg_pres_{recipe_key_suffix}",
                    help="Normal sekitar 1013 hPa. Tekanan tinggi musim dingin sering menahan polusi dekat tanah.",
                )
                render_html_block(
                    f'<div class="lg-field-hint">Asli: <strong>{float(defaults["PRES"]):.1f} hPa</strong></div>'
                )

            r2_c1, r2_c2 = st.columns(2)
            with r2_c1:
                ir_val = int(
                    st.number_input(
                        "Lama Hujan Beruntun (Jam)",
                        min_value=0,
                        max_value=36,
                        value=int(prefill["Ir"]),
                        step=1,
                        key=f"pg_ir_{recipe_key_suffix}",
                        help="Jumlah jam hujan berturut-turut hingga t-1; hujan membantu membilas partikel polusi.",
                    )
                )
                render_html_block(
                    f'<div class="lg-field-hint">Asli sensor: <strong>{int(defaults["Ir"])} jam</strong></div>'
                )
            with r2_c2:
                is_val = int(
                    st.number_input(
                        "Lama Salju Beruntun (Jam)",
                        min_value=0,
                        max_value=36,
                        value=int(prefill["Is"]),
                        step=1,
                        key=f"pg_is_{recipe_key_suffix}",
                        help="Jumlah jam turun salju berturut-turut hingga t-1.",
                    )
                )
                render_html_block(
                    f'<div class="lg-field-hint">Asli sensor: <strong>{int(defaults["Is"])} jam</strong></div>'
                )

            with st.expander("Pengaturan Lanjutan (Opsional — Mode Memori TimesFM)"):
                use_live_tfm = st.toggle(
                    "Muat bobot penuh PyTorch TimesFM v3.0 (1.32 GB RAM) untuk simulasi yang dimodifikasi",
                    value=False,
                    help=(
                        "Biarkan nonaktif untuk respons super cepat (<100 MB RAM) menggunakan aproksimasi delta "
                        "dari cache Parquet. Aktifkan hanya jika ingin menjalankan inferensi penuh PyTorch 330M di CPU."
                    ),
                )

            submit_label = "Jalankan Simulasi Prediksi"

        submitted = st.form_submit_button(
            submit_label,
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
        )

    if submitted:
        if not selected_models:
            st.warning("Silakan pilih minimal 1 model AI terlebih dahulu sebelum menjalankan prediksi.")
            return

        user_inputs: dict[str, Any] = {
            "pm25_lag1": pm25_lag1,
            "TEMP": temp_val,
            "DEWP": dewp_val,
            "PRES": pres_val,
            "wind_speed": wind_val,
            "cbwd": cbwd_val,
            "Ir": int(ir_val),
            "Is": int(is_val),
        }
        changed_params = _compute_changed_parameters(defaults, user_inputs) if is_whatif_mode else []
        is_modified = bool(changed_params)

        t_start = time.perf_counter()
        history_df, x_row_df, target_row = build_playground_window_and_features(
            target_ts=target_ts,
            weather_overrides=user_inputs if is_modified else None,
        )
        if is_h6_mode:
            preds_map_h6, timesfm_pis_h6 = predict_models_on_playground_h6(
                selected_models=selected_models,
                target_ts=target_ts,
                history_df=history_df,
                x_row_df=x_row_df,
                is_modified_what_if=is_modified,
                use_live_timesfm_on_what_if=use_live_tfm,
            )
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            future_idx = pd.date_range(target_ts, periods=6, freq="h")
            actual_slice = clean_df.reindex(future_idx)
            actual_vals_h6 = [
                float(v) if pd.notna(v) else float("nan") for v in actual_slice["pm2.5"].to_numpy(dtype=float)
            ]
            obs_flags_h6 = [bool(v) if pd.notna(v) else False for v in actual_slice["is_observed"].to_numpy()]
            st.session_state["playground_last_result"] = {
                "mode": selected_mode,
                "horizon_mode": HORIZON_MODE_H6,
                "scenario_ts": ts_key,
                "target_ts": target_ts,
                "history_df": history_df,
                "preds_map_h6": preds_map_h6,
                "timesfm_pis_h6": timesfm_pis_h6,
                "actual_vals_h6": actual_vals_h6,
                "observed_flags_h6": obs_flags_h6,
                "lag1_val": float(history_df["pm2.5"].iloc[-1]),
                "is_modified": is_modified,
                "is_blind": False,
                "requested_whatif": is_whatif_mode,
                "changed_params": changed_params,
                "scenario_tag": scenario_spec.tag,
                "elapsed_ms": elapsed_ms,
            }
        else:
            preds_map, timesfm_pis = predict_models_on_playground(
                selected_models=selected_models,
                target_ts=target_ts,
                history_df=history_df,
                x_row_df=x_row_df,
                is_modified_what_if=is_modified,
                use_live_timesfm_on_what_if=use_live_tfm,
            )
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0

            st.session_state["playground_last_result"] = {
                "mode": selected_mode,
                "horizon_mode": HORIZON_MODE_H1,
                "scenario_ts": ts_key,
                "target_ts": target_ts,
                "history_df": history_df,
                "preds_map": preds_map,
                "timesfm_pis": timesfm_pis,
                "actual_val": float(target_row["pm2.5"]),
                "is_observed": bool(target_row["is_observed"]),
                "lag1_val": float(history_df["pm2.5"].iloc[-1]),
                "is_modified": is_modified,
                "is_blind": False,
                "requested_whatif": is_whatif_mode,
                "changed_params": changed_params,
                "scenario_tag": scenario_spec.tag,
                "elapsed_ms": elapsed_ms,
            }

    result = st.session_state.get("playground_last_result")
    expected_h_mode = HORIZON_MODE_H6 if is_h6_mode else HORIZON_MODE_H1
    is_stale_context = result is not None and (
        result.get("mode") != selected_mode
        or result.get("scenario_ts") != ts_key
        or result.get("horizon_mode", HORIZON_MODE_H1) != expected_h_mode
    )
    if result is None or is_stale_context:
        st.caption(
            "Mode, horizon, atau skenario baru dipilih — tekan tombol di atas untuk menghitung prediksi terbaru."
            if is_stale_context
            else "Tekan tombol di atas untuk menjalankan prediksi dan melihat hasil lengkapnya."
        )
        return

    res_ts = result["target_ts"]
    lag1_val: float = result["lag1_val"]
    is_mod: bool = result["is_modified"]
    requested_whatif: bool = bool(result.get("requested_whatif", False))

    if result.get("horizon_mode") == HORIZON_MODE_H6:
        preds_map_h6: dict[str, list[float]] = result["preds_map_h6"]
        timesfm_pis_h6: dict[str, tuple[list[float], list[float]]] = dict(result.get("timesfm_pis_h6", {}))
        actual_vals_h6: list[float] = result["actual_vals_h6"]
        obs_flags_h6: list[bool] = result["observed_flags_h6"]
        end_ts = res_ts + pd.Timedelta(hours=5)

        render_section_header(
            eyebrow="LANGKAH 04 · HASIL LINTASAN 6 JAM (H+1 s.d. H+6)",
            title=f"Hasil Ramalan 6 Jam — {res_ts.strftime('%d %b %Y %H:%M')} s.d. {end_ts.strftime('%H:%M')}",
        )
        if requested_whatif and not is_mod:
            st.warning("Belum ada parameter cuaca yang diubah — hasil ditampilkan sebagai uji kejadian nyata 6 jam.")

        _render_result_verdict_h6(result)

        fig_h6 = plot_playground_forecast_h6(
            history_df=result["history_df"],
            target_ts=res_ts,
            preds_map_h6=preds_map_h6,
            actual_vals_h6=None if is_mod else actual_vals_h6,
            observed_flags_h6=None if is_mod else obs_flags_h6,
            timesfm_pis_h6=timesfm_pis_h6,
        )
        st.plotly_chart(fig_h6, width="stretch", theme=None)

        with st.expander("Cara membaca grafik lintasan 6 jam (fan/trajectory) di atas"):
            st.markdown(
                "- **Garis hitam bertitik bulat**: Riwayat konsentrasi PM2.5 selama 24 jam terakhir (`t-24` s.d. `t-1`).\n"
                "- **Garis putus-putus & titik belah ketupat berwarna**: Lintasan ramalan 6 titik ke depan (`H+1` s.d. `H+6`, "
                "jam `t` sampai `t+5`) untuk masing-masing model.\n"
                "- **Pita arsir semi-transparan (TimesFM)**: Pita ketidakpastian kuantil `P10–P90` yang melebar secara alami "
                "seiring bertambahnya jarak waktu ramalan.\n"
                "- **Garis hitam solid + bintang emas** *(pada Uji Kejadian Nyata)*: Fakta sensor asli dari jam `t` s.d. `t+5`."
            )

        render_section_header(
            title="Status Bahaya Puncak 6 Jam Per Model (Standar US EPA)",
            subtitle="Setiap kartu menampilkan konsentrasi maksimum yang diprediksi dalam 6 jam ke depan (H+1..H+6) sebagai dasar peringatan dini.",
            level=3,
        )
        h6_items = list(preds_map_h6.items())
        obs_actuals_only = [v for v, ok in zip(actual_vals_h6, obs_flags_h6, strict=False) if ok]
        ref_peak_actual = float(max(obs_actuals_only)) if (not is_mod and obs_actuals_only) else None
        if len(h6_items) == 1:
            m_name, seq = h6_items[0]
            peak_idx = int(np.argmax(seq))
            pi_pair = (
                (timesfm_pis_h6[m_name][0][peak_idx], timesfm_pis_h6[m_name][1][peak_idx])
                if m_name in timesfm_pis_h6
                else None
            )
            render_epa_result_card(
                f"{m_name} (Puncak H+{peak_idx + 1})",
                float(seq[peak_idx]),
                lag1_val=lag1_val,
                timesfm_pi=pi_pair,
                actual_val=ref_peak_actual,
            )
        else:
            cols = st.columns(2)
            for idx, (m_name, seq) in enumerate(h6_items):
                peak_idx = int(np.argmax(seq))
                pi_pair = (
                    (timesfm_pis_h6[m_name][0][peak_idx], timesfm_pis_h6[m_name][1][peak_idx])
                    if m_name in timesfm_pis_h6
                    else None
                )
                with cols[idx % 2]:
                    render_epa_result_card(
                        f"{m_name} (Puncak H+{peak_idx + 1})",
                        float(seq[peak_idx]),
                        lag1_val=lag1_val,
                        timesfm_pi=pi_pair,
                        actual_val=ref_peak_actual,
                    )

        # Hourly H+1..H+6 schedule table comparing all selected models vs actuals
        future_ts = pd.date_range(res_ts, periods=6, freq="h")
        sched_rows: list[dict[str, Any]] = []
        for step in range(6):
            r_dict: dict[str, Any] = {
                "Horizon": f"H+{step + 1}",
                "Waktu": future_ts[step].strftime("%d %b %H:%M"),
            }
            if not is_mod:
                r_dict["Aktual (µg/m³)"] = round(actual_vals_h6[step], 1) if obs_flags_h6[step] else None
            for m_name, seq in h6_items:
                r_dict[m_name] = round(float(seq[step]), 2)
            sched_rows.append(r_dict)

        render_section_header(
            title="Jadwal Proyeksi Per Jam (H+1 s.d. H+6)",
            subtitle="Perbandingan angka prediksi tiap jam ke depan (µg/m³) untuk seluruh model yang dipilih.",
            level=3,
        )
        st.dataframe(pd.DataFrame(sched_rows), width="stretch", hide_index=True)

        mode_label = (
            "Simulasi 'Bagaimana Jika?' 6 Jam (Dimodifikasi)" if is_mod else "Uji Kejadian Nyata (Multi-Horizon 6 Jam)"
        )
        active_models_str = ", ".join(sorted(get_loaded_models())) or "Tidak ada"
        st.caption(
            f"Mode: {mode_label} · Waktu proses {result['elapsed_ms']:.1f} ms · Model di RAM: {active_models_str}"
        )
        return

    preds_map = result["preds_map"]
    actual_val = result["actual_val"]
    is_obs = result["is_observed"]
    timesfm_pis: dict[str, tuple[float, float]] = dict(result.get("timesfm_pis", {}))

    render_section_header(
        eyebrow="LANGKAH 04 · HASIL & INTERPRETASI",
        title=f"Hasil Uji Coba Ramal — {res_ts.strftime('%d %b %Y, %H:%M')}",
    )

    if requested_whatif and not is_mod:
        st.warning("Belum ada parameter cuaca yang diubah — hasil ditampilkan sebagai uji kejadian nyata.")

    # 1. Plain-Language Executive Verdict Banner
    _render_result_verdict(result)

    # 2. Interactive 24h Trajectory Chart + Reading Guide
    fig_pg = plot_playground_forecast(
        history_df=result["history_df"],
        target_ts=res_ts,
        preds_map=preds_map,
        actual_val=None if is_mod else actual_val,
        is_actual_observed=is_obs,
        timesfm_pis=timesfm_pis,
    )
    st.plotly_chart(fig_pg, width="stretch", theme=None)

    with st.expander("Cara membaca grafik lintasan di atas"):
        st.markdown(
            "- **Garis hitam bertitik bulat**: Riwayat konsentrasi PM2.5 nyata selama 24 jam terakhir sebelum jam target.\n"
            "- **Garis putus-putus & titik belah ketupat berwarna**: Proyeksi masing-masing model untuk 1 jam berikutnya.\n"
            "- **Bintang hitam bertepi emas** *(muncul pada Uji Kejadian Nyata)*: Fakta sensor asli pada jam target — "
            "semakin dekat titik model ke bintang ini, semakin akurat tebakannya.\n"
            "- **Garis vertikal pada TimesFM**: Rentang keyakinan P10–P90 (80% area kemungkinan prediksi).\n"
            "- **Pita warna latar belakang**: Zona tingkat bahaya kualitas udara standar US EPA (hijau aman hingga merah berbahaya)."
        )

    # 3. EPA Status Cards (Grid of 1 or 2 columns depending on model count)
    render_section_header(
        title="Rincian Per Model, Status US EPA, & Saran Kesehatan",
        subtitle="Setiap kartu menerjemahkan angka prediksi menjadi status keselamatan udara dan langkah perlindungan praktis.",
        level=3,
    )
    items = list(preds_map.items())
    ref_actual = actual_val if (not is_mod and is_obs) else None
    if len(items) == 1:
        m_name, p_val = items[0]
        pi_for_model = timesfm_pis.get(m_name)
        render_epa_result_card(m_name, p_val, lag1_val=lag1_val, timesfm_pi=pi_for_model, actual_val=ref_actual)
    else:
        cols = st.columns(2)
        for idx, (m_name, p_val) in enumerate(items):
            with cols[idx % 2]:
                pi_for_model = timesfm_pis.get(m_name)
                render_epa_result_card(
                    m_name,
                    p_val,
                    lag1_val=lag1_val,
                    timesfm_pi=pi_for_model,
                    actual_val=ref_actual,
                )

    # 4. Summary Comparison Table across Selected Models
    summary_rows = []
    for m_name, p_val in items:
        badge = get_epa_badge_info(p_val)
        row_dict: dict[str, Any] = {
            "Model": m_name,
            "Prediksi (µg/m³)": round(p_val, 2),
            "Delta t-1": round(p_val - lag1_val, 2),
            "Status US EPA": f"{badge.level_code} · {badge.short_label}",
        }
        if not is_mod and is_obs:
            row_dict["Fakta Asli"] = round(actual_val, 1)
            row_dict["Error"] = round(abs(p_val - actual_val), 2)
        if m_name in timesfm_pis:
            pi_lo, pi_hi = timesfm_pis[m_name]
            row_dict["Rentang P10–P90"] = f"{pi_lo:.1f} – {pi_hi:.1f}"
        summary_rows.append(row_dict)

    render_section_header(
        title="Tabel Ringkasan Perbandingan Model",
        subtitle=(
            "Diurutkan dari selisih error paling kecil terhadap fakta sensor asli."
            if (not is_mod and is_obs)
            else "Membandingkan respons masing-masing model terhadap simulasi cuaca yang Anda atur."
        ),
        level=3,
    )
    sum_df = pd.DataFrame(summary_rows)
    if "Error" in sum_df.columns and len(sum_df) > 1:
        sum_df = sum_df.sort_values("Error", ascending=True)
    st.dataframe(sum_df, width="stretch", hide_index=True)

    # Compact Technical Telemetry Footer
    mode_label = "Simulasi 'Bagaimana Jika?' (Dimodifikasi)" if is_mod else "Uji Kejadian Nyata (Rolling 1-Jam)"
    active_models_str = ", ".join(sorted(get_loaded_models())) or "Tidak ada"
    st.caption(f"Mode: {mode_label} · Waktu proses {result['elapsed_ms']:.1f} ms · Model di RAM: {active_models_str}")
