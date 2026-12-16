"""Memory-optimized data and lazy-loaded model state management for Streamlit.

Enforces `@st.cache_resource` per-model lazy loading so models are only loaded
into RAM on demand when selected by the user, preventing OOM crashes on
memory-constrained deployment servers.
"""

from contextlib import nullcontext
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline

from beijing_pm25.config import AppConfig, load_config
from beijing_pm25.domain.features import (
    build_blind_calendar_features,
    engineer_deterministic_features,
    inverse_pm25,
    make_tabular_feature_names,
)
from beijing_pm25.domain.models import build_blind_train_only_pipeline
from beijing_pm25.io.repositories import ArtifactRepository

HORIZON_MODE_H1 = "1 Jam (t)"
HORIZON_MODE_H6 = "6 Jam (t s.d. t+5)"
HORIZON_MODES: list[str] = [HORIZON_MODE_H1, HORIZON_MODE_H6]

TIMESFM_COV_MODEL = "TimesFM v3.0 (+ Kovariat)"
TIMESFM_ZERO_SHOT_MODEL = "TimesFM v3.0 (Zero-Shot)"
TIMESFM_MODELS: set[str] = {TIMESFM_COV_MODEL, TIMESFM_ZERO_SHOT_MODEL}

ALL_MODELS: list[str] = [
    TIMESFM_COV_MODEL,
    "HistGradientBoosting",
    TIMESFM_ZERO_SHOT_MODEL,
    "RandomForest",
    "Ridge",
    "DecisionTree",
    "Naive Persistence",
]

SKLEARN_LAZY_MODELS: set[str] = {
    "HistGradientBoosting",
    "RandomForest",
    "Ridge",
    "DecisionTree",
}

MODEL_COLORS: dict[str, str] = {
    TIMESFM_COV_MODEL: "#4f46e5",
    "HistGradientBoosting": "#e11d48",
    TIMESFM_ZERO_SHOT_MODEL: "#059669",
    "RandomForest": "#2563eb",
    "Ridge": "#7c3aed",
    "DecisionTree": "#0891b2",
    "Naive Persistence": "#d97706",
}

BLIND_TRAIN_MODELS: list[str] = [
    "HistGradientBoosting (Train Only)",
    "RandomForest (Train Only)",
    "Ridge (Train Only)",
    "DecisionTree (Train Only)",
    "Seasonal Baseline (Train 2010–2012)",
]

BLIND_MODEL_BASE_MAP: dict[str, str] = {
    "HistGradientBoosting (Train Only)": "HistGradientBoosting",
    "RandomForest (Train Only)": "RandomForest",
    "Ridge (Train Only)": "Ridge",
    "DecisionTree (Train Only)": "DecisionTree",
}

BLIND_MODEL_COLORS: dict[str, str] = {
    "HistGradientBoosting (Train Only)": "#e11d48",
    "RandomForest (Train Only)": "#2563eb",
    "Ridge (Train Only)": "#7c3aed",
    "DecisionTree (Train Only)": "#0891b2",
    "Seasonal Baseline (Train 2010–2012)": "#d97706",
}

MODEL_SPECS: dict[str, dict[str, str]] = {
    TIMESFM_COV_MODEL: {
        "family": "Decoder-Only Foundation Model + 16 Kovariat Meteorologi & Kalender (Google Research)",
        "complexity": "330 Juta Parameter | 0 Epoch Training Lokal (Konteks 512 Jam + 12 Cuaca Past-Only + 4 Kalender)",
        "how_it_works": (
            "Memperluas Foundation Model TimesFM v3.0 (konteks 512 jam) dengan 12 kovariat cuaca past-only "
            "(DEWP, TEMP, PRES, temp_dewp_spread, wind_speed, Iws_log, is_snow, is_rain, dan 4 one-hot arah angin) "
            "serta 4 kovariat kalender past+future (hour/month sin-cos) menggunakan Z-normalization."
        ),
        "pros": (
            "Juara #1 Overall pada Test 2014: MAE terendah (11.186 µg/m³), RMSE terendah (20.693 µg/m³), "
            "R² tertinggi (0.9510), dan Skill vs Naive (+6.47%), dilengkapi pita ketidakpastian P10–P90."
        ),
        "cons": (
            "Bobot model besar (1.32 GB) dengan beban inferensi CPU paling lama (~795 dtk untuk 1 tahun penuh "
            "dibanding <0.1 dtk pada HistGradientBoosting), sehingga ideal memakai cache atau akselerasi GPU."
        ),
    },
    "HistGradientBoosting": {
        "family": "Gradient Boosted Decision Trees (Ensemble Bertingkat)",
        "complexity": "Ringan (~1.2 MB RAM) | 155 Iterasi Pohon (Early Stopping)",
        "how_it_works": (
            "Membangun pohon keputusan kecil (31 daun) secara berurutan (estafet), di mana setiap pohon baru "
            "khusus mempelajari dan mengoreksi selisih kesalahan dari pohon sebelumnya menggunakan fungsi "
            "tujuan L1 (loss='absolute_error')."
        ),
        "pros": (
            "Juara #1 Akurasi 6-Kelas EPA (80.73%) & MedAE (6.169 µg/m³), model ML lokal terbaik (MAE 11.315 µg/m³), "
            "sangat cepat (<0.1s) dan hemat memori (~1.2 MB RAM)."
        ),
        "cons": "Pada puncak kabut asap ekstrem (>500 µg/m³), prediksi sedikit tertahan di batas rata-rata daun (~490 µg/m³).",
    },
    TIMESFM_ZERO_SHOT_MODEL: {
        "family": "Decoder-Only Time-Series Foundation Model — Univariat (Google Research)",
        "complexity": "330 Juta Parameter | 0 Epoch Training Lokal (Zero-Shot Univariat, Konteks 512 Jam)",
        "how_it_works": (
            "Jaringan Transformer pra-terlatih pada >1 triliun titik data dunia. Membaca gelombang PM2.5 sepanjang "
            "512 jam (~3 minggu) ke belakang tanpa fitur cuaca tambahan dan tanpa pelatihan ulang pada data Beijing, "
            "serta menghasilkan prediksi probabilistik kuantil P10–P90."
        ),
        "pros": (
            "Juara #1 Deteksi Alarm Bahaya >150 µg/m³ (Akurasi 96.44%, F1 91.14%), tajam pada polusi ekstrem "
            "(>250 µg/m³) tanpa batas atap daun, serta menyediakan pita ketidakpastian P10–P90."
        ),
        "cons": "Tidak membaca variabel cuaca (angin/hujan) dan ukuran bobot besar (1.32 GB) sehingga inferensi CPU lebih lambat.",
    },
    "RandomForest": {
        "family": "Bagging Ensemble (200 Pohon Keputusan Paralel)",
        "complexity": "Menengah (~75 MB RAM) | 200 Pohon Paralel (max_depth=20)",
        "how_it_works": (
            "Menumbuhkan 200 pohon keputusan independen secara paralel pada sampel bootstrap acak dan subset "
            "separuh fitur (max_features=0.5), lalu merata-ratakan prediksi seluruh pohon untuk menekan variansi."
        ),
        "pros": (
            "RMSE terbaik di antara model Scikit-Learn (20.797 µg/m³, R² 0.9506), sangat tangguh saat polusi "
            "tersapu angin kencang mendadak (|Δ| > 30 µg/m³) dengan inferensi cepat (0.15s)."
        ),
        "cons": "Ukuran artefak memori paling besar di antara model scikit-learn (~75 MB) sehingga wajib di-lazy load.",
    },
    "Ridge": {
        "family": "Linear Regression dengan Regularisasi Penalti L2",
        "complexity": "Sangat Ringan (<0.1 MB RAM) | 1 Langkah Solusi Matriks Langsung",
        "how_it_works": (
            "Memodelkan kombinasi linier dari 456 fitur lag 24 jam dengan penalti L2 (alpha=0.1) untuk "
            "meredam multikolinearitas tinggi antarvariabel cuaca (suhu, titik embun, dan tekanan udara)."
        ),
        "pros": "Pelatihan & inferensi tercepat (<0.05s), sangat hemat memori, dan memiliki RMSE (21.356 µg/m³) lebih baik daripada Naive Baseline.",
        "cons": "Kurang fleksibel menangkap interaksi non-linier antara kelembapan, arah angin, dan akumulasi polutan.",
    },
    "DecisionTree": {
        "family": "Single Pruned CART Decision Tree (Pohon Tunggal)",
        "complexity": "Sangat Ringan (<0.1 MB RAM) | 1 Pohon Tunggal (max_depth=6)",
        "how_it_works": (
            "Membagi ruang fitur melalui aturan percabangan if-else bertingkat hingga kedalaman maksimum 6 tingkat "
            "dengan minimal 50 sampel per daun untuk mencegah overfitting."
        ),
        "pros": "Sangat mudah diinterpretasikan secara visual dan super cepat dieksekusi.",
        "cons": "Prediksi berbentuk patahan tangga kaku (piecewise constant) sehingga MAE (12.477 µg/m³) kalah dari ensemble pohon.",
    },
    "Naive Persistence": {
        "family": "Causal Persistence Baseline (y_hat_t = y_{t-1})",
        "complexity": "0 Parameter (Instan) | Tolok Ukur Wajib Time-Series",
        "how_it_works": (
            "Mengasumsikan konsentrasi PM2.5 pada jam target t sama persis dengan konsentrasi teramati 1 jam "
            "sebelumnya (t-1). Menjadi tolok ukur ilmiah karena autokorelasi lag-1 mencapai 0.965."
        ),
        "pros": "Tanpa beban komputasi, sangat akurat saat udara tenang/stagnan tanpa perubahan cuaca.",
        "cons": "Selalu terlambat 1 jam (lagging effect) dan gagal parah saat terjadi lonjakan/sapuan angin mendadak (MAE melonjak ke 56.18 µg/m³).",
    },
}


def mark_model_loaded(model_name: str) -> None:
    """Records a model as active in session state for the RAM lazy-load monitor."""
    if "loaded_models" not in st.session_state:
        st.session_state["loaded_models"] = set()
    st.session_state["loaded_models"].add(model_name)


def get_loaded_models() -> set[str]:
    """Returns the set of model names currently loaded in session/resource cache."""
    if "loaded_models" not in st.session_state:
        st.session_state["loaded_models"] = set()
    return set(st.session_state["loaded_models"])


@st.cache_resource(show_spinner=False)
def get_app_config() -> AppConfig:
    """Loads and validates the global AppConfig once per server process."""
    return load_config()


@st.cache_data(show_spinner=False)
def get_leaderboard_df() -> pd.DataFrame:
    """Loads the persisted 2014 Test benchmark leaderboard."""
    cfg = get_app_config()
    repo = ArtifactRepository(cfg.paths.artifacts_dir)
    df = repo.load_csv(cfg.paths.leaderboard_csv, index_col=0)
    return df.loc[[m for m in df.index if m != "DummyMean"]].copy()


@st.cache_data(show_spinner=False)
def get_epa_metrics_df() -> pd.DataFrame:
    """Loads the persisted 6-class EPA and >150 alarm accuracy report."""
    cfg = get_app_config()
    repo = ArtifactRepository(cfg.paths.artifacts_dir)
    return repo.load_csv(cfg.paths.epa_metrics_csv, index_col=0)


@st.cache_data(show_spinner="Memuat dataset bersih Beijing PM2.5...")
def get_cleaned_dataset_df() -> pd.DataFrame:
    """Loads the full 43,800-row leakage-free cleaned dataset CSV."""
    cfg = get_app_config()
    df = pd.read_csv(cfg.paths.cleaned_data_csv, parse_dates=["datetime"], index_col="datetime")
    return df


@st.cache_data(show_spinner=False)
def get_test_predictions_df() -> pd.DataFrame:
    """Loads the persisted 2014 Test hourly predictions and TimesFM quantiles."""
    cfg = get_app_config()
    repo = ArtifactRepository(cfg.paths.artifacts_dir)
    return repo.load_parquet(cfg.paths.test_predictions_parquet)


@st.cache_data(show_spinner=False)
def get_timesfm_ablation_df() -> pd.DataFrame | None:
    """Loads the Validation 2013 TimesFM covariate ablation table if persisted."""
    cfg = get_app_config()
    ablation_path = cfg.paths.artifacts_dir / "timesfm3_covariates_ablation_val2013.csv"
    if not ablation_path.exists():
        return None
    return pd.read_csv(ablation_path)


def has_h6_reports() -> bool:
    """Returns True when all persisted H=6 evaluation reports and trajectory caches are ready."""
    cfg = get_app_config()
    return (
        cfg.paths.h6_leaderboard_csv.exists()
        and cfg.paths.h6_per_horizon_metrics_csv.exists()
        and cfg.paths.h6_epa_metrics_csv.exists()
        and cfg.paths.h6_test_predictions_parquet.exists()
    )


@st.cache_data(show_spinner=False)
def get_h6_leaderboard_df() -> pd.DataFrame:
    """Loads the persisted 2014 Test aggregate multi-horizon (H=6) leaderboard."""
    cfg = get_app_config()
    repo = ArtifactRepository(cfg.paths.h6_reports_dir)
    df = repo.load_csv(cfg.paths.h6_leaderboard_csv, index_col=0)
    return df.loc[[m for m in df.index if m != "DummyMean"]].copy()


@st.cache_data(show_spinner=False)
def get_h6_per_horizon_df() -> pd.DataFrame:
    """Loads per-horizon (H+1..H+6) regression and EPA metrics for 2014 Test."""
    cfg = get_app_config()
    df = pd.read_csv(cfg.paths.h6_per_horizon_metrics_csv)
    return df.loc[df["Model"] != "DummyMean"].copy()


@st.cache_data(show_spinner=False)
def get_h6_epa_metrics_df() -> pd.DataFrame:
    """Loads the persisted 6-class EPA and >150 alarm aggregate report for H=6."""
    cfg = get_app_config()
    repo = ArtifactRepository(cfg.paths.h6_reports_dir)
    return repo.load_csv(cfg.paths.h6_epa_metrics_csv, index_col=0)


@st.cache_data(show_spinner=False)
def get_h6_test_predictions_df() -> pd.DataFrame:
    """Loads the persisted 2014 Test 6-hour trajectory predictions and TimesFM P10/P90 quantiles."""
    cfg = get_app_config()
    repo = ArtifactRepository(cfg.paths.h6_reports_dir)
    return repo.load_parquet(cfg.paths.h6_test_predictions_parquet)


@st.cache_resource(show_spinner=False)
def get_h6_preprocessor_bundle() -> dict[str, Any]:
    """Lazy-loads the lightweight H=6 preprocessor & target scaler bundle (~15 KB)."""
    cfg = get_app_config()
    repo = ArtifactRepository(cfg.paths.h6_models_dir)
    prep_path = cfg.paths.h6_models_dir / "preprocessor.joblib"
    if prep_path.exists():
        return repo.load_bundle(prep_path)
    return get_preprocessor_bundle()


@st.cache_resource(show_spinner="Lazy-loading model H=6 ke RAM...")
def lazy_load_sklearn_model_h6(model_name: str) -> Pipeline:
    """Lazy-loads a SINGLE requested H=6 multi-output scikit-learn Pipeline into RAM."""
    cfg = get_app_config()
    repo = ArtifactRepository(cfg.paths.h6_models_dir)
    model_file = cfg.paths.h6_models_dir / f"{model_name}.joblib"
    if not model_file.exists():
        raise FileNotFoundError(
            f"Artefak model H=6 '{model_file}' belum tersedia. Jalankan `beijing-pm25 train --horizon 6`."
        )
    bundle = repo.load_bundle(model_file)
    pipeline: Pipeline = bundle["pipeline"]
    return pipeline


@st.cache_resource(show_spinner=False)
def get_preprocessor_bundle() -> dict[str, Any]:
    """Lazy-loads only the lightweight preprocessor & target scaler (~15 KB)."""
    cfg = get_app_config()
    repo = ArtifactRepository(cfg.paths.artifacts_dir)
    prep_path = cfg.paths.models_dir / "preprocessor.joblib"
    if prep_path.exists():
        return repo.load_bundle(prep_path)
    return repo.load_bundle(cfg.paths.best_model_bundle_joblib)


@st.cache_resource(show_spinner="Lazy-loading model ke RAM...")
def lazy_load_sklearn_model(model_name: str) -> Pipeline:
    """Lazy-loads a SINGLE requested scikit-learn Pipeline into RAM via `@st.cache_resource`.

    Args:
        model_name: One of ``HistGradientBoosting``, ``RandomForest``, ``Ridge``, ``DecisionTree``.

    Returns:
        Trained ``sklearn.pipeline.Pipeline`` for the requested model only.
    """
    cfg = get_app_config()
    repo = ArtifactRepository(cfg.paths.artifacts_dir)
    model_file = cfg.paths.models_dir / f"{model_name}.joblib"
    if not model_file.exists():
        raise FileNotFoundError(
            f"Artefak model '{model_file}' belum tersedia. Jalankan skrip ekspor artefak terlebih dahulu."
        )
    bundle = repo.load_bundle(model_file)
    pipeline: Pipeline = bundle["pipeline"]
    return pipeline


@st.cache_resource(show_spinner="Memuat bobot PyTorch TimesFM v3.0 (330M) ke RAM...")
def lazy_load_timesfm_forecaster() -> Any:
    """Lazy-loads Google Research TimesFM v3.0 into RAM ONLY when live custom inference is requested."""
    from timesfm import TimesFM3Forecaster

    cfg = get_app_config()
    tfm_cfg = cfg.models.timesfm
    return TimesFM3Forecaster.from_pretrained(
        tfm_cfg.model_id,
        device="cuda" if tfm_cfg.use_gpu else "cpu",
        per_core_batch_size=tfm_cfg.batch_size,
        local_files_only=tfm_cfg.local_files_only,
    )


def build_playground_window_and_features(
    target_ts: pd.Timestamp,
    weather_overrides: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Builds the 24-hour context history and 456-column lag row for a target hour in 2014.

    Args:
        target_ts: Target forecast timestamp inside 2014.
        weather_overrides: Optional user overrides applied to the most recent lag hour ``t-1``
            (e.g., ``pm25_lag1``, ``TEMP``, ``DEWP``, ``PRES``, ``wind_speed``, ``cbwd``, ``Ir``, ``Is``).

    Returns:
        Tuple of ``(window_24h_raw_df, X_1x456_df, target_row_series)``.
    """
    cfg = get_app_config()
    clean_df = get_cleaned_dataset_df()
    prep_bundle = get_preprocessor_bundle()
    preprocessor = prep_bundle["hourly_preprocessor"]
    lookback = int(prep_bundle["lookback_hours"])

    loc = clean_df.index.get_loc(target_ts)
    if not isinstance(loc, int) or loc < lookback:
        raise ValueError(f"Timestamp {target_ts} tidak memiliki histori {lookback} jam yang cukup.")

    history_df = clean_df.iloc[loc - lookback : loc].copy()
    target_row = clean_df.iloc[loc].copy()

    # Reconstruct categorical cbwd string column expected by hourly_preprocessor
    ohe_cols = ["cbwd_NE", "cbwd_NW", "cbwd_SE", "cbwd_cv"]
    cbwd_labels = history_df[ohe_cols].idxmax(axis=1).str.removeprefix("cbwd_")
    history_df["cbwd"] = cbwd_labels

    # Reconstruct approximate cumulative Iws from Iws_log for deterministic re-engineering if overridden
    history_df["Iws"] = np.expm1(history_df["Iws_log"])

    if weather_overrides:
        last_idx = history_df.index[-1]
        if "pm25_lag1" in weather_overrides:
            history_df.loc[last_idx, "pm2.5"] = float(weather_overrides["pm25_lag1"])
        if "TEMP" in weather_overrides:
            history_df.loc[last_idx, "TEMP"] = float(weather_overrides["TEMP"])
        if "DEWP" in weather_overrides:
            history_df.loc[last_idx, "DEWP"] = min(
                float(weather_overrides["DEWP"]), float(history_df.loc[last_idx, "TEMP"])
            )
        if "PRES" in weather_overrides:
            history_df.loc[last_idx, "PRES"] = float(weather_overrides["PRES"])
        if "cbwd" in weather_overrides:
            new_cbwd = str(weather_overrides["cbwd"])
            history_df.loc[last_idx, "cbwd"] = new_cbwd
            for ohe_col in ohe_cols:
                history_df.loc[last_idx, ohe_col] = 1.0 if ohe_col == f"cbwd_{new_cbwd}" else 0.0
        if "wind_speed" in weather_overrides:
            ws = max(0.0, float(weather_overrides["wind_speed"]))
            prev_cbwd = str(history_df.iloc[-2]["cbwd"])
            prev_iws = float(history_df.iloc[-2]["Iws"])
            curr_cbwd = str(history_df.loc[last_idx, "cbwd"])
            history_df.loc[last_idx, "Iws"] = (prev_iws + ws) if curr_cbwd == prev_cbwd else ws
        if "Ir" in weather_overrides:
            history_df.loc[last_idx, "Ir"] = int(weather_overrides["Ir"])
        if "Is" in weather_overrides:
            history_df.loc[last_idx, "Is"] = int(weather_overrides["Is"])

        history_df = engineer_deterministic_features(history_df)
        if "wind_speed" in weather_overrides:
            history_df.loc[last_idx, "wind_speed"] = max(0.0, float(weather_overrides["wind_speed"]))

    base_cols = cfg.features.numeric_base_cols + cfg.features.categorical_base_cols
    scaled_24h = pd.DataFrame(preprocessor.transform(history_df[base_cols]), index=history_df.index)
    col_names = make_tabular_feature_names(scaled_24h.columns.tolist(), lookback)
    x_row_df = pd.DataFrame(
        scaled_24h.to_numpy(dtype=np.float32).reshape(1, -1),
        index=[target_ts],
        columns=col_names,
    )
    return history_df, x_row_df, target_row


def predict_models_on_playground(
    selected_models: list[str],
    target_ts: pd.Timestamp,
    history_df: pd.DataFrame,
    x_row_df: pd.DataFrame,
    is_modified_what_if: bool,
    use_live_timesfm_on_what_if: bool = False,
) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
    """Runs predictions ONLY for the user-selected models using lazy-loaded resources.

    Args:
        selected_models: List of model names selected by the user.
        target_ts: Target forecast timestamp.
        history_df: 24-hour historical DataFrame ending at ``t-1``.
        x_row_df: Single-row 456-column feature DataFrame.
        is_modified_what_if: Whether the user altered weather/PM2.5 sliders from raw history.
        use_live_timesfm_on_what_if: Whether to lazy-load live PyTorch TimesFM on modified inputs.

    Returns:
        Tuple of ``(predictions_ugm3_dict, timesfm_p10_p90_by_model_dict)``.
    """
    prep_bundle = get_preprocessor_bundle()
    target_scaler = prep_bundle["target_scaler"]
    preds: dict[str, float] = {}
    timesfm_pis: dict[str, tuple[float, float]] = {}

    for name in selected_models:
        if name == "Naive Persistence":
            mark_model_loaded(name)
            preds[name] = round(float(history_df["pm2.5"].iloc[-1]), 2)

        elif name in SKLEARN_LAZY_MODELS:
            pipe = lazy_load_sklearn_model(name)
            mark_model_loaded(name)
            pred_sc = pipe.predict(x_row_df)
            pred_raw = float(
                np.clip(target_scaler.inverse_transform(np.asarray(pred_sc).reshape(-1, 1))[0, 0], 0.0, None)
            )
            preds[name] = round(pred_raw, 2)

        elif name in TIMESFM_MODELS:
            is_cov = name == TIMESFM_COV_MODEL
            pred_col = f"pred_{name}"
            q10_col = "timesfm_cov_q10" if is_cov else "timesfm_q10"
            q90_col = "timesfm_cov_q90" if is_cov else "timesfm_q90"
            test_export = get_test_predictions_df()

            if not is_modified_what_if and target_ts in test_export.index and pred_col in test_export.columns:
                mark_model_loaded(f"{name} · Parquet Cache")
                row = test_export.loc[target_ts]
                preds[name] = round(float(row[pred_col]), 2)
                if q10_col in row and q90_col in row:
                    timesfm_pis[name] = (round(float(row[q10_col]), 2), round(float(row[q90_col]), 2))
            elif use_live_timesfm_on_what_if:
                forecaster = lazy_load_timesfm_forecaster()
                mark_model_loaded(f"{name} · Live PyTorch 330M")
                clean_df = get_cleaned_dataset_df()
                cfg = get_app_config()
                ctx_len = cfg.models.timesfm.context_len
                loc = clean_df.index.get_loc(target_ts)
                assert isinstance(loc, int)
                ctx_512 = clean_df["pm2.5"].iloc[loc - ctx_len : loc].to_numpy(dtype=np.float32).copy()
                ctx_512[-len(history_df) :] = history_df["pm2.5"].to_numpy(dtype=np.float32)

                if is_cov:
                    po_cols = cfg.features.timesfm_past_only_cov_cols
                    pf_cols = cfg.features.timesfm_past_future_cov_cols
                    po_arr = clean_df[po_cols].iloc[loc - ctx_len : loc].to_numpy(dtype=np.float32).T.copy()
                    po_arr[:, -len(history_df) :] = history_df[po_cols].to_numpy(dtype=np.float32).T
                    pf_arr = clean_df[pf_cols].iloc[loc - ctx_len : loc + 1].to_numpy(dtype=np.float32).T.copy()
                    out = forecaster.predict(
                        context=ctx_512,
                        horizon=1,
                        past_only_covariates=po_arr,
                        past_future_covariates=pf_arr,
                        return_quantiles=True,
                        make_positive=True,
                        use_znorm=True,
                    )
                else:
                    out = forecaster.predict(
                        context=ctx_512,
                        horizon=1,
                        return_quantiles=True,
                        make_positive=True,
                    )
                preds[name] = round(float(out.forecast[0]), 2)
                if out.quantiles is not None:
                    timesfm_pis[name] = (round(float(out.quantiles[0, 0]), 2), round(float(out.quantiles[0, -1]), 2))
            else:
                # Lightweight delta-adjusted zero-RAM approximation if user tweaked lag-1 without loading 1.32GB PyTorch
                mark_model_loaded(f"{name} · Fast Cache + Delta")
                row = test_export.loc[target_ts]
                base_pred = float(row[pred_col])
                orig_lag1 = float(test_export.loc[target_ts, "pred_Naive Persistence"])
                new_lag1 = float(history_df["pm2.5"].iloc[-1])
                adjusted = max(0.0, base_pred + 0.88 * (new_lag1 - orig_lag1))
                preds[name] = round(adjusted, 2)

    return preds, timesfm_pis


def predict_models_on_playground_h6(
    selected_models: list[str],
    target_ts: pd.Timestamp,
    history_df: pd.DataFrame,
    x_row_df: pd.DataFrame,
    is_modified_what_if: bool,
    use_live_timesfm_on_what_if: bool = False,
) -> tuple[dict[str, list[float]], dict[str, tuple[list[float], list[float]]]]:
    """Runs 6-hour-ahead (t..t+5) trajectory predictions ONLY for user-selected models via lazy loading.

    Args:
        selected_models: List of model names selected by the user.
        target_ts: Forecast origin timestamp ``t`` (horizon covers ``t .. t+5``).
        history_df: 24-hour historical DataFrame ending at ``t-1``.
        x_row_df: Single-row 456-column feature DataFrame.
        is_modified_what_if: Whether the user altered weather/PM2.5 sliders from raw history.
        use_live_timesfm_on_what_if: Whether to lazy-load live PyTorch TimesFM on modified inputs.

    Returns:
        Tuple of ``(preds_6h_by_model, timesfm_p10_p90_6h_by_model)``.
    """
    cfg = get_app_config()
    horizon = cfg.splits.multi_horizon_hours
    prep_bundle = get_h6_preprocessor_bundle()
    target_scaler = prep_bundle["target_scaler"]

    preds_h6: dict[str, list[float]] = {}
    timesfm_pis_h6: dict[str, tuple[list[float], list[float]]] = {}

    for name in selected_models:
        if name == "Naive Persistence":
            mark_model_loaded(f"{name} (H=6)")
            last_val = round(float(history_df["pm2.5"].iloc[-1]), 2)
            preds_h6[name] = [last_val] * horizon

        elif name in SKLEARN_LAZY_MODELS:
            pipe = lazy_load_sklearn_model_h6(name)
            mark_model_loaded(f"{name} (H=6)")
            parallel_ctx = (
                joblib.parallel_config(backend="threading")
                if isinstance(pipe.named_steps["regressor"], MultiOutputRegressor)
                else nullcontext()
            )
            with parallel_ctx:
                pred_sc = pipe.predict(x_row_df)
            pred_raw = np.clip(inverse_pm25(np.asarray(pred_sc), target_scaler), 0.0, None).reshape(-1)
            preds_h6[name] = [round(float(v), 2) for v in pred_raw[:horizon]]

        elif name in TIMESFM_MODELS:
            is_cov = name == TIMESFM_COV_MODEL
            pred_cols = [f"pred_{name}_h{s}" for s in range(1, horizon + 1)]
            q10_prefix = "timesfm_cov_q10" if is_cov else "timesfm_q10"
            q90_prefix = "timesfm_cov_q90" if is_cov else "timesfm_q90"
            q10_cols = [f"{q10_prefix}_h{s}" for s in range(1, horizon + 1)]
            q90_cols = [f"{q90_prefix}_h{s}" for s in range(1, horizon + 1)]

            h6_export = get_h6_test_predictions_df()
            if (
                not is_modified_what_if
                and target_ts in h6_export.index
                and all(c in h6_export.columns for c in pred_cols)
            ):
                mark_model_loaded(f"{name} (H=6) · Parquet Cache")
                row = h6_export.loc[target_ts]
                preds_h6[name] = [round(float(row[c]), 2) for c in pred_cols]
                if all(c in row for c in q10_cols) and all(c in row for c in q90_cols):
                    timesfm_pis_h6[name] = (
                        [round(float(row[c]), 2) for c in q10_cols],
                        [round(float(row[c]), 2) for c in q90_cols],
                    )
            elif use_live_timesfm_on_what_if:
                forecaster = lazy_load_timesfm_forecaster()
                mark_model_loaded(f"{name} (H=6) · Live PyTorch 330M")
                clean_df = get_cleaned_dataset_df()
                ctx_len = cfg.models.timesfm.context_len
                loc = clean_df.index.get_loc(target_ts)
                assert isinstance(loc, int)
                ctx_512 = clean_df["pm2.5"].iloc[loc - ctx_len : loc].to_numpy(dtype=np.float32).copy()
                ctx_512[-len(history_df) :] = history_df["pm2.5"].to_numpy(dtype=np.float32)

                if is_cov:
                    po_cols = cfg.features.timesfm_past_only_cov_cols
                    pf_cols = cfg.features.timesfm_past_future_cov_cols
                    po_arr = clean_df[po_cols].iloc[loc - ctx_len : loc].to_numpy(dtype=np.float32).T.copy()
                    po_arr[:, -len(history_df) :] = history_df[po_cols].to_numpy(dtype=np.float32).T
                    pf_arr = clean_df[pf_cols].iloc[loc - ctx_len : loc + horizon].to_numpy(dtype=np.float32).T.copy()
                    out = forecaster.predict(
                        context=ctx_512,
                        horizon=horizon,
                        past_only_covariates=po_arr,
                        past_future_covariates=pf_arr,
                        return_quantiles=True,
                        make_positive=True,
                        use_znorm=True,
                    )
                else:
                    out = forecaster.predict(
                        context=ctx_512,
                        horizon=horizon,
                        return_quantiles=True,
                        make_positive=True,
                        use_znorm=True,
                    )
                preds_h6[name] = [round(float(v), 2) for v in np.asarray(out.forecast[:horizon])]
                if out.quantiles is not None:
                    q_mat = np.asarray(out.quantiles[:horizon, :])
                    timesfm_pis_h6[name] = (
                        [round(float(v), 2) for v in q_mat[:, 0]],
                        [round(float(v), 2) for v in q_mat[:, -1]],
                    )
            else:
                # Lightweight exponentially decayed delta-adjusted cache approximation when What-If sliders change
                mark_model_loaded(f"{name} (H=6) · Fast Cache + Delta")
                if target_ts in h6_export.index and all(c in h6_export.columns for c in pred_cols):
                    row = h6_export.loc[target_ts]
                    orig_lag1 = float(row["pred_Naive Persistence_h1"])
                    new_lag1 = float(history_df["pm2.5"].iloc[-1])
                    delta = new_lag1 - orig_lag1
                    preds_h6[name] = [
                        round(max(0.0, float(row[c]) + (0.88 ** (step + 1)) * delta), 2)
                        for step, c in enumerate(pred_cols)
                    ]
                    if all(c in row for c in q10_cols) and all(c in row for c in q90_cols):
                        timesfm_pis_h6[name] = (
                            [
                                round(max(0.0, float(row[c]) + (0.88 ** (step + 1)) * delta), 2)
                                for step, c in enumerate(q10_cols)
                            ],
                            [
                                round(max(0.0, float(row[c]) + (0.88 ** (step + 1)) * delta), 2)
                                for step, c in enumerate(q90_cols)
                            ],
                        )
                else:
                    last_val = round(float(history_df["pm2.5"].iloc[-1]), 2)
                    preds_h6[name] = [last_val] * horizon

    return preds_h6, timesfm_pis_h6


@st.cache_data(show_spinner=False)
def get_train_seasonal_profile() -> tuple[dict[tuple[int, int], float], float, int]:
    """Computes pure Train-only (2010–2012) median PM2.5 per ``(month, hour)`` with zero Test exposure."""
    cfg = get_app_config()
    clean_df = get_cleaned_dataset_df()
    train_obs = clean_df.loc[(clean_df["split"] == "train") & (clean_df["is_observed"].astype(bool))].copy()
    train_end = pd.Timestamp(cfg.splits.train_end_dt)
    if not (train_obs.index <= train_end).all():
        raise ValueError("Train-only boundary violated inside get_train_seasonal_profile.")

    dt_idx = pd.DatetimeIndex(train_obs.index)
    grouped = train_obs.groupby([dt_idx.month, dt_idx.hour])["pm2.5"].median()
    profile_map = {(int(k[0]), int(k[1])): float(v) for k, v in grouped.items()}
    global_median = float(train_obs["pm2.5"].median())
    return profile_map, global_median, int(len(train_obs))


@st.cache_resource(show_spinner="Melatih model tebak buta murni pada data Train (2010–2012)...")
def lazy_load_blind_train_model(base_model_name: str) -> Pipeline:
    """Lazy-trains and caches a blind calendar-only model strictly on Train (2010–2012) observations.

    Guarantees mathematically zero exposure to Validation (2013) or Test (2014) rows.
    """
    cfg = get_app_config()
    clean_df = get_cleaned_dataset_df()
    train_obs = clean_df.loc[(clean_df["split"] == "train") & (clean_df["is_observed"].astype(bool))].copy()
    train_end = pd.Timestamp(cfg.splits.train_end_dt)
    if not (train_obs.index <= train_end).all():
        raise ValueError("Train-only boundary violated inside lazy_load_blind_train_model.")

    x_train = build_blind_calendar_features(pd.DatetimeIndex(train_obs.index))
    y_train = train_obs["pm2.5"].to_numpy(dtype=np.float32)
    pipe = build_blind_train_only_pipeline(base_model_name, random_state=cfg.random_state)
    pipe.fit(x_train, y_train)
    return pipe


def predict_blind_train_only_for_day(
    selected_models: list[str],
    target_ts: pd.Timestamp,
) -> tuple[dict[str, float], pd.DataFrame, dict[str, Any]]:
    """Runs pure Train-only blind predictions for a chosen 2014 date & hour (zero Test input to models).

    Models receive ONLY deterministic calendar timestamps (0 rows of 2013/2014 sensor or weather
    data). Ground-truth 2014 observations are fetched strictly AFTER prediction for post-hoc scoring.

    Args:
        selected_models: List of model names from ``BLIND_TRAIN_MODELS``.
        target_ts: Chosen timestamp inside Test year 2014.

    Returns:
        Tuple of ``(target_hour_preds_map, full_24h_day_comparison_df, metadata_dict)``.
    """
    day_start = target_ts.normalize()
    day_hours = pd.date_range(day_start, periods=24, freq="h")
    x_day = build_blind_calendar_features(day_hours)

    profile_map, train_global_median, train_obs_count = get_train_seasonal_profile()
    seasonal_day = np.array(
        [profile_map.get((int(ts.month), int(ts.hour)), train_global_median) for ts in day_hours],
        dtype=np.float64,
    )

    # Strictly blind prediction loop: zero Test 2014 data enters any model
    day_preds: dict[str, np.ndarray] = {}
    target_hour_idx = int(target_ts.hour)
    target_preds: dict[str, float] = {}

    for model_name in selected_models:
        if model_name == "Seasonal Baseline (Train 2010–2012)":
            mark_model_loaded(model_name)
            day_preds[model_name] = np.round(seasonal_day, 2)
            target_preds[model_name] = round(float(seasonal_day[target_hour_idx]), 2)
        elif model_name in BLIND_MODEL_BASE_MAP:
            base_name = BLIND_MODEL_BASE_MAP[model_name]
            pipe = lazy_load_blind_train_model(base_name)
            mark_model_loaded(model_name)
            raw_pred = np.clip(np.asarray(pipe.predict(x_day), dtype=np.float64), 0.0, None)
            day_preds[model_name] = np.round(raw_pred, 2)
            target_preds[model_name] = round(float(raw_pred[target_hour_idx]), 2)

    # Post-hoc ground-truth reveal (never passed to models)
    clean_df = get_cleaned_dataset_df()
    actual_slice = clean_df.reindex(day_hours)
    day_df = pd.DataFrame(
        {
            "y_true_ugm3": actual_slice["pm2.5"].to_numpy(dtype=float),
            "is_observed": actual_slice["is_observed"].fillna(False).astype(bool).to_numpy(),
        },
        index=day_hours,
    )
    for model_name, arr in day_preds.items():
        day_df[f"pred_{model_name}"] = arr

    target_actual = float(day_df.loc[target_ts, "y_true_ugm3"])
    target_observed = bool(day_df.loc[target_ts, "is_observed"])
    seasonal_ref = round(float(seasonal_day[target_hour_idx]), 2)

    meta: dict[str, Any] = {
        "actual_val": target_actual,
        "is_observed": target_observed,
        "seasonal_ref": seasonal_ref,
        "train_obs_count": train_obs_count,
        "train_global_median": round(train_global_median, 1),
    }
    return target_preds, day_df, meta
