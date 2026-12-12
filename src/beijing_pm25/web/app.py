"""Main Streamlit application shell with `st.navigation` and Liquid Glass sidebar monitor."""

from html import escape

import streamlit as st

from beijing_pm25.web.pages.data_overview import render_data_overview_page
from beijing_pm25.web.pages.home import render_home_page
from beijing_pm25.web.pages.models_benchmark import render_models_benchmark_page
from beijing_pm25.web.pages.playground import render_playground_page
from beijing_pm25.web.state import ALL_SIX_MODELS, get_loaded_models
from beijing_pm25.web.ui import inject_custom_css, render_html_block


def _render_sidebar_memory_panel() -> None:
    """Renders the brand header and live `@st.cache_resource` RAM status monitor in the sidebar."""
    loaded = get_loaded_models()
    active_count = 0
    rows_html: list[str] = []

    for model_name in ALL_SIX_MODELS:
        is_active = any(
            loaded_item == model_name
            or loaded_item.startswith(f"{model_name} (")
            or (model_name.startswith("TimesFM") and loaded_item.startswith("TimesFM"))
            or (model_name == "Naive Persistence" and loaded_item.startswith("Seasonal Baseline"))
            for loaded_item in loaded
        )
        if is_active:
            active_count += 1
        state_cls = "is-active" if is_active else "is-standby"
        state_text = "Aktif" if is_active else "Standby"
        rows_html.append(
            f"""
            <li class="lg-ram-row">
                <span class="lg-ram-name">{escape(model_name)}</span>
                <span class="lg-ram-status {state_cls}">
                    <span class="lg-status-dot {state_cls}" aria-hidden="true"></span>
                    {state_text}
                </span>
            </li>
            """
        )

    with st.sidebar:
        render_html_block(
            """
            <div class="lg-sidebar-brand">
                <div class="lg-sidebar-eyebrow">BEIJING AIR QUALITY</div>
                <div class="lg-sidebar-title">PM2.5 Forecast Studio</div>
                <div class="lg-sidebar-sub">
                    Sistem prediksi kualitas udara per jam dan peringatan dini standar US EPA.
                </div>
            </div>
            """
        )

        render_html_block(
            f"""
            <section class="lg-ram-panel" aria-label="Status memori model">
                <div class="lg-ram-header">
                    <span class="lg-ram-title">Optimasi Memori</span>
                    <span class="lg-ram-count">{active_count} / {len(ALL_SIX_MODELS)} Aktif</span>
                </div>
                <div class="lg-ram-desc">
                    Model dimuat ke RAM (<code>@st.cache_resource</code>) hanya saat dipilih pada menu
                    <strong>Uji Coba Ramal</strong>.
                </div>
                <ul class="lg-ram-list">
                    {"".join(rows_html)}
                </ul>
            </section>
            """
        )

        if st.button("Bersihkan Cache RAM", icon=":material/delete_sweep:", width="stretch"):
            st.cache_resource.clear()
            st.session_state["loaded_models"] = set()
            st.rerun()

        render_html_block(
            """
            <div class="lg-sidebar-meta">
                <div><strong>Arsitektur:</strong> mlops-industrialization</div>
                <div><strong>Dataset:</strong> Beijing PM2.5 (2010–2014)</div>
                <div><strong>Evaluasi:</strong> Kronologis · Zero Leakage</div>
            </div>
            """
        )


def run_app() -> None:
    """Configures wide layout, navigation across 4 pages, and executes the active page."""
    st.set_page_config(
        page_title="Prediksi Kualitas Udara Beijing (PM2.5)",
        page_icon=":material/air:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    page_home = st.Page(
        render_home_page,
        title="Beranda",
        icon=":material/space_dashboard:",
        url_path="beranda",
        default=True,
    )
    page_data = st.Page(
        render_data_overview_page,
        title="Penjelasan Data & EDA",
        icon=":material/query_stats:",
        url_path="data-eda",
    )
    page_bench = st.Page(
        render_models_benchmark_page,
        title="Model & Evaluasi",
        icon=":material/leaderboard:",
        url_path="models-benchmark",
    )
    page_playground = st.Page(
        render_playground_page,
        title="Uji Coba Ramal",
        icon=":material/tune:",
        url_path="forecasting-playground",
    )

    st.session_state["_nav_pages"] = {
        "beranda": page_home,
        "data-eda": page_data,
        "models-benchmark": page_bench,
        "forecasting-playground": page_playground,
    }

    nav = st.navigation([page_home, page_data, page_bench, page_playground], position="sidebar")
    nav.run()
    _render_sidebar_memory_panel()
