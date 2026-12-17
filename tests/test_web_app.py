"""End-to-end headless UI & lazy-loading tests for the Streamlit deployment app."""

import re
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from beijing_pm25.web.state import (
    ALL_MODELS,
    TIMESFM_COV_MODEL,
    TIMESFM_ZERO_SHOT_MODEL,
    build_playground_window_and_features,
    get_app_config,
    get_timesfm_ablation_df,
    predict_models_on_playground,
)
from beijing_pm25.web.ui import get_epa_badge_info


def test_epa_badge_tiers_cover_all_six_statuses() -> None:
    assert get_epa_badge_info(5.0).short_label == "Baik"
    assert get_epa_badge_info(22.0).short_label == "Sedang"
    assert get_epa_badge_info(45.0).short_label == "Tidak Sehat bagi Kelompok Sensitif"
    assert get_epa_badge_info(90.0).short_label == "Tidak Sehat"
    assert get_epa_badge_info(180.0).short_label == "Sangat Tidak Sehat"
    assert "Berbahaya" in get_epa_badge_info(350.0).short_label


def test_lazy_load_individual_model_artifacts_exist() -> None:
    cfg = get_app_config()
    assert (cfg.paths.models_dir / "preprocessor.joblib").exists()
    for name in ("HistGradientBoosting", "RandomForest", "Ridge", "DecisionTree"):
        assert (cfg.paths.models_dir / f"{name}.joblib").exists()


def test_playground_prediction_all_seven_models_and_what_if() -> None:
    assert len(ALL_MODELS) == 7
    assert TIMESFM_COV_MODEL in ALL_MODELS
    assert TIMESFM_ZERO_SHOT_MODEL in ALL_MODELS

    ts = pd.Timestamp("2014-02-25 00:00:00")
    hist_df, x_row_df, _ = build_playground_window_and_features(ts)
    assert x_row_df.shape == (1, 456)

    preds, pis = predict_models_on_playground(
        selected_models=ALL_MODELS,
        target_ts=ts,
        history_df=hist_df,
        x_row_df=x_row_df,
        is_modified_what_if=False,
    )
    assert set(preds.keys()) == set(ALL_MODELS)
    assert all(val >= 0.0 for val in preds.values())
    assert TIMESFM_COV_MODEL in pis and pis[TIMESFM_COV_MODEL][0] <= pis[TIMESFM_COV_MODEL][1]
    assert TIMESFM_ZERO_SHOT_MODEL in pis and pis[TIMESFM_ZERO_SHOT_MODEL][0] <= pis[TIMESFM_ZERO_SHOT_MODEL][1]

    # Verify What-If override path alters predictions without crashing (including + Kovariat)
    hist_mod, x_mod, _ = build_playground_window_and_features(
        ts,
        weather_overrides={"pm25_lag1": 35.0, "wind_speed": 12.0, "cbwd": "NW"},
    )
    assert float(hist_mod["cbwd_NW"].iloc[-1]) == 1.0
    assert float(hist_mod["cbwd_cv"].iloc[-1]) == 0.0
    preds_mod, _ = predict_models_on_playground(
        selected_models=["HistGradientBoosting", "Naive Persistence", TIMESFM_COV_MODEL, TIMESFM_ZERO_SHOT_MODEL],
        target_ts=ts,
        history_df=hist_mod,
        x_row_df=x_mod,
        is_modified_what_if=True,
        use_live_timesfm_on_what_if=False,
    )
    assert preds_mod["Naive Persistence"] == 35.0
    assert preds_mod["HistGradientBoosting"] < preds["HistGradientBoosting"]
    assert preds_mod[TIMESFM_COV_MODEL] < preds[TIMESFM_COV_MODEL]

    ablation_df = get_timesfm_ablation_df()
    assert ablation_df is not None and not ablation_df.empty
    assert "cov16_ctx512" in ablation_df["Config"].values


def test_streamlit_home_and_navigation_renders_cleanly() -> None:
    app_path = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.metric) >= 4
    # On initial Home load, zero models should be eagerly loaded into RAM
    assert at.session_state["loaded_models"] == set()


def test_streamlit_all_other_pages_and_playground_submit() -> None:
    page_scripts = {
        "data": (
            "from beijing_pm25.web.pages.data_overview import render_data_overview_page\nrender_data_overview_page()"
        ),
        "bench": (
            "from beijing_pm25.web.pages.models_benchmark import render_models_benchmark_page\n"
            "render_models_benchmark_page()"
        ),
        "glossary": ("from beijing_pm25.web.pages.glossary import render_glossary_page\nrender_glossary_page()"),
    }
    for script in page_scripts.values():
        at_page = AppTest.from_string(script, default_timeout=30)
        at_page.run()
        assert not at_page.exception

    at_pg = AppTest.from_string(
        "from beijing_pm25.web.pages.playground import render_playground_page\nrender_playground_page()",
        default_timeout=60,
    )
    at_pg.run()
    assert not at_pg.exception

    # Before clicking "Jalankan Prediksi", no prediction result is computed yet
    assert "playground_last_result" not in at_pg.session_state

    # Click the form submit button "Jalankan Prediksi"
    at_pg.button[0].click().run()
    assert not at_pg.exception
    res = at_pg.session_state["playground_last_result"]
    assert TIMESFM_COV_MODEL in res["preds_map"]
    assert "HistGradientBoosting" in res["preds_map"]
    assert TIMESFM_COV_MODEL in res["timesfm_pis"]
    # Verify only the selected models (not all 7) were lazy-loaded!
    loaded = at_pg.session_state["loaded_models"]
    assert "HistGradientBoosting" in loaded
    assert "Ridge" not in loaded


def test_web_package_contains_no_emoticons() -> None:
    """Ensures zero emoji or emoticon characters remain anywhere in the Streamlit web layer."""
    emoji_pattern = re.compile("[\U0001f300-\U0001faff\u2600-\u27bf\ufe0f\u20e3]")
    web_root = Path(__file__).resolve().parents[1] / "src" / "beijing_pm25" / "web"
    offenders: list[str] = []
    for py_file in sorted(web_root.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        found = emoji_pattern.findall(text)
        if found:
            offenders.append(f"{py_file.name}: {found}")
    assert not offenders, f"Found unexpected emoticons/emojis: {offenders}"


def test_eda_timeseries_includes_non_empty_validation_split() -> None:
    """Ensures Train, Validation (2013), and Test (2014) traces all render with data."""
    from beijing_pm25.web.charts import plot_eda_timeseries
    from beijing_pm25.web.state import get_cleaned_dataset_df

    df = get_cleaned_dataset_df()
    fig = plot_eda_timeseries(df, resolution="Harian (Rata-rata)")
    traces = {t.name: len(t.x) for t in fig.data}
    assert traces.get("Train (2010–2012)", 0) > 1000
    assert traces.get("Validation (2013)", 0) > 300
    assert traces.get("Test (2014)", 0) > 300


def test_playground_whatif_recipes_and_diff_tracking() -> None:
    """Verifies 1-click What-If weather recipes and human-readable parameter diffs."""
    from beijing_pm25.web.pages.playground import (
        MODE_WHATIF,
        _apply_whatif_recipe,
        _compute_changed_parameters,
    )

    base = {
        "pm25_lag1": 382.0,
        "TEMP": 1.0,
        "DEWP": 0.0,
        "PRES": 1020.0,
        "wind_speed": 1.8,
        "cbwd": "cv",
        "Ir": 0,
        "Is": 0,
    }
    gale = _apply_whatif_recipe(base, "nw_gale")
    assert gale["cbwd"] == "NW"
    assert gale["wind_speed"] == 15.0
    diffs = _compute_changed_parameters(base, gale)
    diff_labels = [d[0] for d in diffs]
    assert "Kecepatan Angin" in diff_labels
    assert "Arah Angin" in diff_labels

    # Headless AppTest switch into What-If mode + submit with recipe
    at_whatif = AppTest.from_string(
        "from beijing_pm25.web.pages.playground import render_playground_page\nrender_playground_page()",
        default_timeout=60,
    )
    at_whatif.run()
    assert not at_whatif.exception
    at_whatif.session_state["playground_mode_selector"] = MODE_WHATIF
    at_whatif.run()
    assert not at_whatif.exception
    # Switch 1-click recipe pill to "Angin Kencang Barat Laut" then submit
    at_whatif.session_state["pg_recipe_2014022500"] = "Angin Kencang Barat Laut"
    at_whatif.run()
    assert not at_whatif.exception
    at_whatif.button[0].click().run()
    assert not at_whatif.exception
    res = at_whatif.session_state["playground_last_result"]
    assert res["is_modified"] is True
    assert len(res["changed_params"]) >= 2


def test_playground_pure_blind_train_only_mode_with_date_and_hour() -> None:
    """Verifies Pure Blind Train-only inference (zero Test input to models) and date/hour selection."""
    from datetime import date

    from beijing_pm25.domain.features import build_blind_calendar_features
    from beijing_pm25.web.pages.playground import MODE_BLIND_TRAIN
    from beijing_pm25.web.state import BLIND_TRAIN_MODELS, predict_blind_train_only_for_day

    idx = pd.date_range("2014-07-19 00:00:00", periods=24, freq="h")
    cal_df = build_blind_calendar_features(idx)
    assert cal_df.shape == (24, 10)
    assert not cal_df.isna().any().any()

    ts = pd.Timestamp("2014-07-19 16:00:00")
    preds, day_df, meta = predict_blind_train_only_for_day(BLIND_TRAIN_MODELS, ts)
    assert set(preds.keys()) == set(BLIND_TRAIN_MODELS)
    assert all(val >= 0.0 for val in preds.values())
    assert len(day_df) == 24
    # Strictly Train (2010–2012) observations only (< 26,280 total hours in Train)
    assert 20_000 < meta["train_obs_count"] <= 26_280

    at_blind = AppTest.from_string(
        "from beijing_pm25.web.pages.playground import render_playground_page\nrender_playground_page()",
        default_timeout=60,
    )
    at_blind.run()
    assert not at_blind.exception
    at_blind.session_state["playground_mode_selector"] = MODE_BLIND_TRAIN
    at_blind.run()
    assert not at_blind.exception

    # Pick custom date & hour in 2014 and run blind forecast
    at_blind.session_state["pg_blind_date_custom_default"] = date(2014, 10, 12)
    at_blind.session_state["pg_blind_hour_custom_default"] = "06:00:00"
    at_blind.run()
    assert not at_blind.exception

    at_blind.button[0].click().run()
    assert not at_blind.exception
    res = at_blind.session_state["playground_last_result"]
    assert res["is_blind"] is True
    assert res["target_ts"] == pd.Timestamp("2014-10-12 06:00:00")
    assert "HistGradientBoosting (Train Only)" in res["preds_map"]
    assert len(res["day_df"]) == 24


def test_glossary_parser_loads_all_categories_and_terms_cleanly() -> None:
    """Verifies GLOSARIUM.md parsing returns all 7 categories with clean plain-text cells."""
    from beijing_pm25.web.pages.glossary import build_category_table_html, load_glossary_df

    df = load_glossary_df()
    assert len(df) >= 90
    assert df["Kategori"].nunique() == 7
    assert list(df.columns) == [
        "Kategori",
        "Istilah",
        "Kepanjangan / Konteks",
        "Maksud / Pengertian",
        "Peran di Proyek",
    ]
    for col in df.columns:
        assert not df[col].astype(str).str.contains(r"\$\$|\$|\*\*", regex=True).any()

    first_cat = str(df["Kategori"].iloc[0])
    cat_df = df[df["Kategori"] == first_cat]
    table_html = build_category_table_html(first_cat, 1, cat_df, query="MLOps")
    assert 'class="lg-glossary-cat-row"' in table_html
    assert 'colspan="4" scope="colgroup"' in table_html
    assert table_html.index("lg-glossary-cat-row") < table_html.index("lg-glossary-head-row")
    assert table_html.index("lg-glossary-head-row") < table_html.index("<tbody>")
    assert f"{len(cat_df)} istilah" in table_html
    assert '<mark class="lg-gl-mark">MLOps</mark>' in table_html

    # Verify headless Streamlit glossary page renders grouped category tables cleanly and filters properly
    at_gl = AppTest.from_string(
        "from beijing_pm25.web.pages.glossary import render_glossary_page\nrender_glossary_page()",
        default_timeout=30,
    )
    at_gl.run()
    assert not at_gl.exception
    cat_table_blocks = [md.value for md in at_gl.markdown if "lg-glossary-table" in md.value]
    assert len(cat_table_blocks) == 7

    at_gl.text_input[0].input("TimesFM").run()
    assert not at_gl.exception
    filtered_blocks = [md.value for md in at_gl.markdown if "lg-glossary-table" in md.value]
    assert 1 <= len(filtered_blocks) < 7
    assert any('<mark class="lg-gl-mark">TimesFM</mark>' in block for block in filtered_blocks)


def test_h6_reports_charts_and_streamlit_multi_horizon_views() -> None:
    """Verifies persisted H=6 reports, 6-step trajectory predictions, and Streamlit H=6 toggles."""
    from beijing_pm25.web.charts import plot_horizon_degradation_curves, plot_playground_forecast_h6
    from beijing_pm25.web.state import (
        HORIZON_MODE_H6,
        get_h6_epa_metrics_df,
        get_h6_leaderboard_df,
        get_h6_per_horizon_df,
        get_h6_test_predictions_df,
        has_h6_reports,
        predict_models_on_playground_h6,
    )

    assert has_h6_reports()
    lb_h6 = get_h6_leaderboard_df()
    per_h6 = get_h6_per_horizon_df()
    epa_h6 = get_h6_epa_metrics_df()
    traj_h6 = get_h6_test_predictions_df()

    assert len(lb_h6) == 7
    assert len(per_h6) == 42  # 7 models x 6 horizons
    assert len(epa_h6) == 7
    assert len(traj_h6) == 8755

    # Verify degradation and fan/trajectory chart builders produce traces cleanly
    fig_deg = plot_horizon_degradation_curves(per_h6, selected_models=ALL_MODELS)
    assert len(fig_deg.data) == 14  # 7 models x (MAE + RMSE)

    ts = pd.Timestamp("2014-02-25 00:00:00")
    hist_df, x_row_df, _ = build_playground_window_and_features(ts)
    preds_h6, pis_h6 = predict_models_on_playground_h6(
        selected_models=ALL_MODELS,
        target_ts=ts,
        history_df=hist_df,
        x_row_df=x_row_df,
        is_modified_what_if=False,
    )
    assert set(preds_h6.keys()) == set(ALL_MODELS)
    assert all(len(seq) == 6 and all(v >= 0.0 for v in seq) for seq in preds_h6.values())
    assert TIMESFM_COV_MODEL in pis_h6 and len(pis_h6[TIMESFM_COV_MODEL][0]) == 6
    assert TIMESFM_ZERO_SHOT_MODEL in pis_h6 and len(pis_h6[TIMESFM_ZERO_SHOT_MODEL][1]) == 6

    fig_fan = plot_playground_forecast_h6(
        history_df=hist_df,
        target_ts=ts,
        preds_map_h6=preds_h6,
        actual_vals_h6=[371.0, 350.0, 330.0, 310.0, 290.0, 270.0],
        observed_flags_h6=[True] * 6,
        timesfm_pis_h6=pis_h6,
    )
    assert len(fig_fan.data) >= 10

    # Headless AppTest: switch Models Benchmark page to 6 Jam (t s.d. t+5)
    at_bench = AppTest.from_string(
        "from beijing_pm25.web.pages.models_benchmark import render_models_benchmark_page\n"
        "render_models_benchmark_page()",
        default_timeout=45,
    )
    at_bench.run()
    assert not at_bench.exception
    at_bench.session_state["bench_horizon_mode"] = HORIZON_MODE_H6
    at_bench.run()
    assert not at_bench.exception

    # Headless AppTest: switch Playground page to 6 Jam (t s.d. t+5) and submit
    at_pg6 = AppTest.from_string(
        "from beijing_pm25.web.pages.playground import render_playground_page\nrender_playground_page()",
        default_timeout=60,
    )
    at_pg6.run()
    assert not at_pg6.exception
    at_pg6.session_state["playground_horizon_mode"] = HORIZON_MODE_H6
    at_pg6.run()
    assert not at_pg6.exception
    at_pg6.button[0].click().run()
    assert not at_pg6.exception
    res6 = at_pg6.session_state["playground_last_result"]
    assert res6["horizon_mode"] == HORIZON_MODE_H6
    assert len(res6["preds_map_h6"]["HistGradientBoosting"]) == 6
    assert len(res6["preds_map_h6"][TIMESFM_COV_MODEL]) == 6
    # Verify per-model lazy loading for H=6: Ridge was NOT selected so not loaded
    loaded_h6 = at_pg6.session_state["loaded_models"]
    assert "HistGradientBoosting (H=6)" in loaded_h6
    assert "Ridge (H=6)" not in loaded_h6
